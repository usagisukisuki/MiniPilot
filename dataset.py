"""
dataset.py - Grounding Dataset

RefCOCOLocalDataset: ローカルの refcoco/refs(unc).p + instances.json を使用。
                     train/val/testA/testB split 対応。referring expression。
COCODetDataset:      COCO 2017 train/val のアノテーション (bbox + category name)。
VGRegionDataset:     Visual Genome region descriptions (phrase + bbox)。
GQASceneGraphDataset: GQA scene graphs (object name/attributes + bbox)。
DAMDataset:          Describe Anything の LVIS / Mapillary 領域キャプション (caption + mask 由来 bbox)。

__getitem__ 戻り値:
    full_img : (3, full_img_size, full_img_size)  SteerViT 用 full image
    bbox_rel : (4,) [x1/W, y1/H, x2/W, y2/H] 相対座標
    text     : str  (referring expression or category name)
"""

from __future__ import annotations
import json
import os
import pickle
import random
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset, ConcatDataset
from torchvision import transforms
from pycocotools.coco import COCO

COCO_ROOT         = "/data2/kato/dataset/coco"
REFCOCO_DIR       = os.path.join(COCO_ROOT, "refcoco")
REFCOCO_PLUS_DIR  = os.path.join(COCO_ROOT, "refcoco+")
REFCOCOG_DIR      = os.path.join(COCO_ROOT, "refcocog")
VG_ROOT           = "/data2/kato/dataset/vg"
GQA_ROOT          = "/data2/kato/dataset/GQA"
DAM_ROOT          = "/data2/kato/dataset/dam"
MAPILLARY_ROOT    = "/data2/kato/dataset/mapillary"
STEERVIT_IMG_SIZE = 336

_FULL_MEAN = (0.485, 0.456, 0.406)
_FULL_STD  = (0.229, 0.224, 0.225)


def _full_img_transform(size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(_FULL_MEAN, _FULL_STD),
    ])


# ── 縮小画像キャッシュ ────────────────────────────────────────────────────────
# HDD 上の元画像をランダムに読むと I/O 律速になるため、学習時は
# tools/build_img_cache.py で作った固定サイズ (例: 224x224) の JPEG を読む。
# Resize((S, S)) で縦横比を無視してリサイズする既存の前処理と同じ結果になる。
# bbox 正規化には index.json に保存した元画像サイズを使う。
_IMG_CACHE: Optional[tuple] = None   # (cache_root, {orig_path: [W, H]})


def image_cache_path(cache_root: str, orig_path: str) -> str:
    import hashlib
    h = hashlib.sha1(os.path.abspath(orig_path).encode("utf-8")).hexdigest()
    return os.path.join(cache_root, h[:2], f"{h}.jpg")


def set_image_cache(cache_root: Optional[str]) -> None:
    """学習用の縮小画像キャッシュを有効化する (None で無効)。"""
    global _IMG_CACHE
    if cache_root is None:
        _IMG_CACHE = None
        return
    with open(os.path.join(cache_root, "index.json"), encoding="utf-8") as f:
        _IMG_CACHE = (cache_root, json.load(f))
    print(f"[image cache] {cache_root}  ({len(_IMG_CACHE[1]):,} 枚)")


def _load_rgb(path: str) -> tuple:
    """(PIL RGB image, (元画像の W, H)) を返す。キャッシュにあればそちらを読む。"""
    if _IMG_CACHE is not None:
        root, index = _IMG_CACHE
        size = index.get(os.path.abspath(path))
        if size is not None:
            return Image.open(image_cache_path(root, path)).convert("RGB"), tuple(size)
    img = Image.open(path).convert("RGB")
    return img, img.size


import re
_FNAME_RE = re.compile(r"^(COCO_(train|val)2014_\d+)_\d+\.jpg$")

def _resolve_img_path(file_name: str, coco_root: str) -> str:
    m = _FNAME_RE.match(file_name)
    if m:
        base   = m.group(1)
        subset = m.group(2)
        return os.path.join(coco_root, f"{subset}2014", f"{base}.jpg")
    for sub in ("train2014", "val2014", "train2017", "val2017"):
        p = os.path.join(coco_root, sub, file_name)
        if os.path.exists(p):
            return p
    return os.path.join(coco_root, file_name)


class RefCOCOLocalDataset(Dataset):
    """
    ローカルの refcoco*/refs(unc|umd).p + instances.json から referring expression を読む。

    split: "train" / "val" / "testA" / "testB"
    fix_text=False (デフォルト): エポックごとにランダムな referring expression を選択。
    fix_text=True: idx ベースの決定論的選択 (teacher cache 使用時に必要)。
    """

    def __init__(
        self,
        refcoco_dir:    str           = REFCOCO_DIR,
        coco_root:      str           = COCO_ROOT,
        split:          str           = "train",
        full_img_size:  int           = STEERVIT_IMG_SIZE,
        min_area:       int           = 32 * 32,
        min_side:       int           = 16,
        max_samples:    Optional[int] = None,
        seed:           int           = 42,
        refs_filename:  Optional[str] = None,
        fix_text:       bool          = False,
    ):
        self.full_transform = _full_img_transform(full_img_size)
        self.rng            = random.Random(seed)
        self.seed           = seed
        self.fix_text       = fix_text

        if refs_filename is None:
            refs_filename = "refs(umd).p" if "refcocog" in refcoco_dir else "refs(unc).p"

        with open(os.path.join(refcoco_dir, "instances.json"), encoding="utf-8") as f:
            instances = json.load(f)
        ann_to_bbox = {a["id"]: a["bbox"] for a in instances["annotations"]}

        with open(os.path.join(refcoco_dir, refs_filename), "rb") as f:
            refs = pickle.load(f)

        samples = []
        for ref in refs:
            if ref["split"] != split:
                continue
            ann_id = ref["ann_id"]
            if ann_id not in ann_to_bbox:
                continue
            x, y, w, h = ann_to_bbox[ann_id]
            if w * h < min_area or w < min_side or h < min_side:
                continue
            sents = [s["sent"] for s in ref["sentences"]]
            if not sents:
                continue
            samples.append({
                "img_path": _resolve_img_path(ref["file_name"], coco_root),
                "bbox":     [x, y, w, h],
                "sents":    sents,
                "ann_id":   ann_id,   # instances.json の annotation id (マスク事前計算用)
            })

        if max_samples is not None:
            samples = random.Random(seed).sample(samples, min(max_samples, len(samples)))

        self.samples        = samples
        self.instances_path = os.path.join(refcoco_dir, "instances.json")
        tag = os.path.basename(refcoco_dir)
        print(f"[RefCOCOLocalDataset:{tag}:{split}] {len(self.samples):,} サンプル")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        s   = self.samples[idx]
        img, (W, H) = _load_rgb(s["img_path"])
        x, y, w, h = s["bbox"]
        bbox_rel = torch.tensor([
            max(0.0, x) / W,
            max(0.0, y) / H,
            min(float(W), x + w) / W,
            min(float(H), y + h) / H,
        ], dtype=torch.float32)
        if self.fix_text:
            text = random.Random(self.seed + idx).choice(s["sents"])
        else:
            text = self.rng.choice(s["sents"])
        return self.full_transform(img), bbox_rel, text


class COCODetDataset(Dataset):
    """COCO Detection データセット。instances_train2017.json 等を使用。"""

    def __init__(
        self,
        ann_file:      str,
        image_dir:     str,
        full_img_size: int           = STEERVIT_IMG_SIZE,
        min_area:      int           = 32 * 32,
        min_side:      int           = 16,
        max_samples:   Optional[int] = None,
        seed:          int           = 42,
    ):
        self.image_dir      = image_dir
        self.full_transform = _full_img_transform(full_img_size)

        coco      = COCO(ann_file)
        cat_names = {c["id"]: c["name"] for c in coco.dataset["categories"]}

        samples = []
        for ann in coco.dataset["annotations"]:
            x, y, w, h = ann["bbox"]
            if w * h < min_area or w < min_side or h < min_side:
                continue
            img_info = coco.loadImgs(ann["image_id"])[0]
            samples.append({
                "img_path": os.path.join(image_dir, img_info["file_name"]),
                "bbox":     [x, y, w, h],
                "img_w":    img_info["width"],
                "img_h":    img_info["height"],
                "text":     cat_names[ann["category_id"]],
            })

        if max_samples is not None:
            samples = random.Random(seed).sample(samples, min(max_samples, len(samples)))

        self.samples = samples
        print(f"[COCODetDataset] {len(self.samples):,} サンプル ({ann_file})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        s    = self.samples[idx]
        img, _ = _load_rgb(s["img_path"])
        W, H = s["img_w"], s["img_h"]
        x, y, w, h = s["bbox"]
        bbox_rel = torch.tensor([
            max(0.0, x) / W,
            max(0.0, y) / H,
            min(float(W), x + w) / W,
            min(float(H), y + h) / H,
        ], dtype=torch.float32)
        return self.full_transform(img), bbox_rel, s["text"]


class VGRegionDataset(Dataset):
    """
    Visual Genome region descriptions データセット。

    region_descriptions.json から phrase (text) と bbox を読む。
    公式 train/val split がないため、画像 ID の昇順ソート後に先頭 (1-val_ratio) を
    train、末尾 val_ratio を val として使用する。
    """

    def __init__(
        self,
        vg_root:       str           = VG_ROOT,
        split:         str           = "train",
        full_img_size: int           = STEERVIT_IMG_SIZE,
        min_area:      int           = 32 * 32,
        min_side:      int           = 16,
        max_samples:   Optional[int] = None,
        seed:          int           = 42,
        val_ratio:     float         = 0.05,
    ):
        self.full_transform = _full_img_transform(full_img_size)
        self.rng            = random.Random(seed)

        img_dirs = [
            os.path.join(vg_root, "VG_100K"),
            os.path.join(vg_root, "VG_100K_2"),
        ]

        with open(os.path.join(vg_root, "region_descriptions.json"), encoding="utf-8") as f:
            raw = json.load(f)

        # 画像 ID でソートして決定論的に分割
        raw.sort(key=lambda x: x["id"])
        n_val   = max(1, int(len(raw) * val_ratio))
        if split == "val":
            raw = raw[-n_val:]
        else:
            raw = raw[:-n_val]

        samples = []
        for img_entry in raw:
            img_id = img_entry["id"]
            img_path = self._find_img(img_id, img_dirs)
            if img_path is None:
                continue
            for region in img_entry["regions"]:
                x, y = region["x"], region["y"]
                w, h = region["width"], region["height"]
                if w * h < min_area or w < min_side or h < min_side:
                    continue
                phrase = region.get("phrase", "").strip()
                if not phrase:
                    continue
                samples.append({
                    "img_path": img_path,
                    "img_id":   img_id,
                    "bbox":     [x, y, w, h],
                    "text":     phrase,
                })

        if max_samples is not None:
            samples = random.Random(seed).sample(samples, min(max_samples, len(samples)))

        self.samples = samples
        print(f"[VGRegionDataset:{split}] {len(self.samples):,} サンプル")

    @staticmethod
    def _find_img(img_id: int, img_dirs: list[str]) -> Optional[str]:
        fname = f"{img_id}.jpg"
        for d in img_dirs:
            p = os.path.join(d, fname)
            if os.path.exists(p):
                return p
        return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        s   = self.samples[idx]
        img, (W, H) = _load_rgb(s["img_path"])
        x, y, w, h = s["bbox"]
        bbox_rel = torch.tensor([
            max(0.0, x) / W,
            max(0.0, y) / H,
            min(float(W), x + w) / W,
            min(float(H), y + h) / H,
        ], dtype=torch.float32)
        return self.full_transform(img), bbox_rel, s["text"]


class GQASceneGraphDataset(Dataset):
    """
    GQA scene graphs データセット。

    train_sceneGraphs.json / val_sceneGraphs.json からオブジェクト名 + 属性を text に使用。
    """

    def __init__(
        self,
        gqa_root:      str           = GQA_ROOT,
        split:         str           = "train",
        full_img_size: int           = STEERVIT_IMG_SIZE,
        min_area:      int           = 32 * 32,
        min_side:      int           = 16,
        max_samples:   Optional[int] = None,
        seed:          int           = 42,
    ):
        self.image_dir      = os.path.join(gqa_root, "images")
        self.full_transform = _full_img_transform(full_img_size)

        sg_file = os.path.join(gqa_root, f"{split}_sceneGraphs.json")
        with open(sg_file, encoding="utf-8") as f:
            scene_graphs = json.load(f)

        samples = []
        for img_id, sg in scene_graphs.items():
            img_w = sg["width"]
            img_h = sg["height"]
            img_path = os.path.join(self.image_dir, f"{img_id}.jpg")
            for obj in sg["objects"].values():
                x, y = obj["x"], obj["y"]
                w, h = obj["w"], obj["h"]
                if w * h < min_area or w < min_side or h < min_side:
                    continue
                name  = obj["name"]
                attrs = obj.get("attributes", [])
                text  = f"{attrs[0]} {name}" if attrs else name
                samples.append({
                    "img_path": img_path,
                    "bbox":     [x, y, w, h],
                    "img_w":    img_w,
                    "img_h":    img_h,
                    "text":     text,
                })

        if max_samples is not None:
            samples = random.Random(seed).sample(samples, min(max_samples, len(samples)))

        self.samples = samples
        print(f"[GQASceneGraphDataset:{split}] {len(self.samples):,} サンプル")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        s    = self.samples[idx]
        img, _ = _load_rgb(s["img_path"])
        W, H = s["img_w"], s["img_h"]
        x, y, w, h = s["bbox"]
        bbox_rel = torch.tensor([
            max(0.0, x) / W,
            max(0.0, y) / H,
            min(float(W), x + w) / W,
            min(float(H), y + h) / H,
        ], dtype=torch.float32)
        return self.full_transform(img), bbox_rel, s["text"]


def _refcoco_eval_image_ids(coco_root: str) -> set:
    """RefCOCO / RefCOCO+ / RefCOCOg の train 以外 (val/test) に含まれる COCO 画像 ID。"""
    ids = set()
    for name, refs_file in (("refcoco", "refs(unc).p"), ("refcoco+", "refs(unc).p"),
                            ("refcocog", "refs(umd).p")):
        p = os.path.join(coco_root, name, refs_file)
        if not os.path.exists(p):
            continue
        with open(p, "rb") as f:
            for ref in pickle.load(f):
                if ref["split"] != "train":
                    ids.add(ref["image_id"])
    return ids


class DAMDataset(Dataset):
    """
    Describe Anything (DAM) の localized caption データ
    (nvidia/describe-anything-dataset の {LVIS,Mapillary}/annotations.json)。

    - text は DAM が生成した領域の詳細キャプション、bbox は mask_rle から計算する。
    - 画像は tar ではなく手元の元画像を使う:
        LVIS      -> {coco_root}/train2017/xxxx.jpg
        Mapillary -> {mapillary_root}/training/images/xxxx.jpg
    - DAM は train 画像のみなので、画像 ID の昇順ソート後に末尾 val_ratio を val とする。
    - LVIS は COCO 画像なので RefCOCO/+/g の val/test 画像を除外する。
    """

    def __init__(
        self,
        source:               str,                      # "LVIS" | "Mapillary"
        split:                str           = "train",
        dam_root:             str           = DAM_ROOT,
        coco_root:            str           = COCO_ROOT,
        mapillary_root:       str           = MAPILLARY_ROOT,
        full_img_size:        int           = STEERVIT_IMG_SIZE,
        min_area:             int           = 32 * 32,
        min_side:             int           = 16,
        max_samples:          Optional[int] = None,
        seed:                 int           = 42,
        val_ratio:            float         = 0.02,
        exclude_refcoco_eval: bool          = True,
    ):
        from pycocotools import mask as mask_utils

        self.full_transform = _full_img_transform(full_img_size)
        with open(os.path.join(dam_root, source, "annotations.json"), encoding="utf-8") as f:
            data = json.load(f)

        if source == "LVIS":
            excluded = _refcoco_eval_image_ids(coco_root) if exclude_refcoco_eval else set()
            data = {k: v for k, v in data.items() if int(k) not in excluded}
            img_path_of = lambda a: os.path.join(coco_root, *a["image"].split("/")[-2:])
        elif source == "Mapillary":
            img_path_of = lambda a: os.path.join(mapillary_root, a["image"])
        else:
            raise ValueError(f"Unknown DAM source: {source!r}")

        img_ids = sorted(data.keys())
        n_val   = max(1, int(len(img_ids) * val_ratio))
        img_ids = img_ids[-n_val:] if split == "val" else img_ids[:-n_val]

        samples = []
        for img_id in img_ids:
            for k, a in enumerate(data[img_id]):
                x, y, w, h = mask_utils.toBbox(a["mask_rle"]).tolist()
                if w * h < min_area or w < min_side or h < min_side:
                    continue
                img_h, img_w = a["mask_rle"]["size"]
                samples.append({
                    "img_path": img_path_of(a),
                    "bbox":     [x, y, w, h],
                    "img_w":    img_w,
                    "img_h":    img_h,
                    "text":     a["caption"].strip(),
                    "src":      (img_id, k),   # annotations.json 内の位置 (マスク事前計算用)
                })
        del data

        if max_samples is not None:
            samples = random.Random(seed).sample(samples, min(max_samples, len(samples)))

        self.samples  = samples
        self.source   = source
        self.ann_path = os.path.join(dam_root, source, "annotations.json")
        print(f"[DAMDataset:{source}:{split}] {len(self.samples):,} サンプル")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple:
        s    = self.samples[idx]
        img, _ = _load_rgb(s["img_path"])
        W, H = s["img_w"], s["img_h"]
        x, y, w, h = s["bbox"]
        bbox_rel = torch.tensor([
            max(0.0, x) / W,
            max(0.0, y) / H,
            min(float(W), x + w) / W,
            min(float(H), y + h) / H,
        ], dtype=torch.float32)
        return self.full_transform(img), bbox_rel, s["text"]


class _IndexedWrapper(Dataset):
    """Dataset wrapper that appends the dataset-level index to each item."""
    def __init__(self, base: Dataset):
        self.base = base
    def __len__(self) -> int:
        return len(self.base)
    def __getitem__(self, idx: int) -> tuple:
        return (*self.base[idx], idx)


class TeacherRowIndex:
    """
    教師キャッシュの行番号 (row) を引く索引。
    RefCOCO 系はサンプル (ref) ごとに文が複数あり、学習時は毎回ランダムに 1 文選ぶため、
    キャッシュは「文」単位で持つ: row = base[sub] + sent_off[sub][local] + 文番号。
    それ以外のデータセットは 1 サンプル = 1 行。
    行の並びは ConcatDataset のサブデータセット順 → サンプル順 → 文順。
    """
    def __init__(self, ds: Dataset):
        import bisect
        import numpy as np
        self._bisect = bisect
        self.subs  = list(ds.datasets) if isinstance(ds, ConcatDataset) else [ds]
        self.cum   = list(ds.cumulative_sizes) if isinstance(ds, ConcatDataset) else [len(ds)]
        self.base, self.sent_off, self.sub_rows = [], [], []
        r = 0
        for d in self.subs:
            self.base.append(r)
            if isinstance(d, RefCOCOLocalDataset):
                counts = np.array([len(s["sents"]) for s in d.samples], dtype=np.int64)
                self.sent_off.append(np.concatenate([[0], np.cumsum(counts)[:-1]]))
                n = int(counts.sum())
            else:
                self.sent_off.append(None)
                n = len(d)
            self.sub_rows.append(n)
            r += n
        self.n_rows = r

    def locate(self, idx: int) -> tuple[int, int]:
        si = self._bisect.bisect_right(self.cum, idx)
        return si, idx - (self.cum[si - 1] if si > 0 else 0)

    def row(self, idx: int, text: str) -> int:
        si, li = self.locate(idx)
        if self.sent_off[si] is None:
            return self.base[si] + li
        j = self.subs[si].samples[li]["sents"].index(text)
        return self.base[si] + int(self.sent_off[si][li]) + j

    def enumerate_rows(self):
        """全行を row 順に (concat idx, 文番号 or -1) の numpy 配列で返す (事前計算用)。"""
        import numpy as np
        gidx = np.empty(self.n_rows, dtype=np.int64)
        sent = np.full(self.n_rows, -1, dtype=np.int32)
        for si, d in enumerate(self.subs):
            start = self.cum[si - 1] if si > 0 else 0
            b = self.base[si]
            if self.sent_off[si] is None:
                gidx[b:b + len(d)] = np.arange(start, start + len(d))
            else:
                for li, s in enumerate(d.samples):
                    o = b + int(self.sent_off[si][li])
                    k = len(s["sents"])
                    gidx[o:o + k] = start + li
                    sent[o:o + k] = np.arange(k)
        return gidx, sent


class _TeacherRowWrapper(Dataset):
    """各サンプルに教師キャッシュの row 番号を付ける (TeacherRowIndex 参照)。"""
    def __init__(self, base: Dataset):
        self.base  = base
        self.index = TeacherRowIndex(base)
    def __len__(self) -> int:
        return len(self.base)
    def __getitem__(self, idx: int) -> tuple:
        img, bbox, text = self.base[idx]
        return img, bbox, text, self.index.row(idx, text)


class _AugmentWrapper(Dataset):
    """学習用データ拡張 (正規化済みテンソル + bbox_rel に対して適用)。

    - bbox を必ず含むランダムクロップ → 元サイズへリサイズし、bbox_rel を変換
    - 明るさ / コントラストのみのカラージッタ
    左右反転・色相変化は "left/right" や色の表現と矛盾するので入れない。
    """
    def __init__(self, base: Dataset, min_scale: float = 0.6, jitter: float = 0.2):
        self.base      = base
        self.min_scale = min_scale
        self.jitter    = jitter
        self.mean = torch.tensor(_FULL_MEAN).view(3, 1, 1)
        self.std  = torch.tensor(_FULL_STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.base)

    def _crop(self, img: torch.Tensor, bbox: torch.Tensor):
        _, H, W = img.shape
        x1, y1, x2, y2 = bbox.clamp(0, 1).tolist()
        s  = self.min_scale + (1 - self.min_scale) * torch.rand(1).item()
        ar = 2 ** ((torch.rand(1).item() * 2 - 1) * 0.415)   # 縦横比 ~[3/4, 4/3]
        cw = min(1.0, max(s * ar ** 0.5, x2 - x1))
        ch = min(1.0, max(s / ar ** 0.5, y2 - y1))
        # bbox がクロップ内に収まる範囲で左上を選ぶ
        lo_x, hi_x = max(0.0, x2 - cw), min(x1, 1.0 - cw)
        lo_y, hi_y = max(0.0, y2 - ch), min(y1, 1.0 - ch)
        cx = lo_x + (hi_x - lo_x) * torch.rand(1).item() if hi_x > lo_x else max(0.0, min(lo_x, 1.0 - cw))
        cy = lo_y + (hi_y - lo_y) * torch.rand(1).item() if hi_y > lo_y else max(0.0, min(lo_y, 1.0 - ch))
        px1, py1 = int(round(cx * W)), int(round(cy * H))
        px2, py2 = max(px1 + 1, int(round((cx + cw) * W))), max(py1 + 1, int(round((cy + ch) * H)))
        crop = img[:, py1:py2, px1:px2].unsqueeze(0)
        crop = torch.nn.functional.interpolate(crop, size=(H, W), mode="bilinear",
                                               align_corners=False, antialias=True)[0]
        # 実際に切り出したピクセル範囲で bbox を変換
        rx1, ry1, rx2, ry2 = px1 / W, py1 / H, px2 / W, py2 / H
        new = torch.tensor([(x1 - rx1) / (rx2 - rx1), (y1 - ry1) / (ry2 - ry1),
                            (x2 - rx1) / (rx2 - rx1), (y2 - ry1) / (ry2 - ry1)])
        return crop, new.clamp(0, 1).to(bbox.dtype)

    def __getitem__(self, idx: int) -> tuple:
        img, bbox, *rest = self.base[idx]
        img, bbox = self._crop(img, bbox)
        if self.jitter > 0:
            x = img * self.std + self.mean                       # 0-1 に戻す
            b = 1 + (torch.rand(1).item() * 2 - 1) * self.jitter  # brightness
            c = 1 + (torch.rand(1).item() * 2 - 1) * self.jitter  # contrast
            x = x * b
            m = x.mean()
            x = ((x - m) * c + m).clamp(0, 1)
            img = (x - self.mean) / self.std
        return (img, bbox, *rest)


class _CappedConcatSampler(torch.utils.data.Sampler):
    """ConcatDataset の一部のサブデータセットについて、1 epoch あたりの件数に上限を付けて
    毎 epoch ランダムに選び直すサンプラー (上限なしのものは全件)。全体はシャッフル。"""
    def __init__(self, concat: ConcatDataset, caps: dict, seed: int = 0):
        self.concat = concat
        self.caps   = caps        # {サブデータセット番号: 上限件数}
        self.seed   = seed
        self.epoch  = 0
        starts = [0] + list(concat.cumulative_sizes[:-1])
        self.ranges = [(s, len(d)) for s, d in zip(starts, concat.datasets)]

    def __len__(self) -> int:
        return sum(min(n, self.caps.get(i, n)) for i, (_, n) in enumerate(self.ranges))

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        parts = []
        for i, (start, n) in enumerate(self.ranges):
            cap = self.caps.get(i)
            idx = torch.randperm(n, generator=g)[:cap] if cap and cap < n else torch.arange(n)
            parts.append(idx + start)
        allidx = torch.cat(parts)
        return iter(allidx[torch.randperm(len(allidx), generator=g)].tolist())


class PresenceDataset(Dataset):
    """「写っているか」(presence) の学習用: (画像, テキスト, ラベル 1/0)。索引は tools/build_presence_index.py。

    1 件ごとに学習画像を 1 枚ランダムに選び、確率 neg_frac でネガ (写っていない)、残りでポジのテキストを作る。
      ネガ: 確率 expr_frac で RefCOCO/+/g の表現 (写っていない COCO カテゴリのもの)、それ以外はカテゴリ名
      ポジ: 写っているカテゴリ名 (表現のポジは通常のデータが担う)
    len は 1 epoch に使う件数 (n_items)。set_epoch で epoch ごとに選び直す。
    """

    def __init__(self, index_dir: str, n_items: int, full_img_size: int = STEERVIT_IMG_SIZE,
                 neg_frac: float = 2 / 3, expr_frac: float = 0.5, seed: int = 0):
        import numpy as np
        self.full_transform = _full_img_transform(full_img_size)
        self.vocab = json.load(open(os.path.join(index_dir, "vocab.json")))
        entries = json.load(open(os.path.join(index_dir, "train.json")))
        self.expr = json.load(open(os.path.join(index_dir, "expr.json")))
        # fork した worker でコピーされないよう、リストではなく numpy 配列に詰める
        self.paths = np.array([e[0] for e in entries])
        pos = [e[1] for e in entries]
        neg = [e[2] for e in entries]
        self.pos_off = np.concatenate([[0], np.cumsum([len(x) for x in pos])]).astype(np.int64)
        self.neg_off = np.concatenate([[0], np.cumsum([len(x) for x in neg])]).astype(np.int64)
        self.pos = np.array([i for x in pos for i in x], dtype=np.int16)
        self.neg = np.array([i for x in neg for i in x], dtype=np.int16)
        self.has_expr = np.array([v in self.expr for v in self.vocab])
        self.n_items, self.neg_frac, self.expr_frac, self.seed, self.epoch = n_items, neg_frac, expr_frac, seed, 0
        print(f"[PresenceDataset] {len(self.paths):,} 画像  vocab={len(self.vocab)}  {n_items:,} 件/epoch")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, idx: int) -> tuple:
        rng = random.Random(hash((self.seed, self.epoch, idx)))
        while True:
            k = rng.randrange(len(self.paths))
            pos = self.pos[self.pos_off[k]:self.pos_off[k + 1]]
            neg = self.neg[self.neg_off[k]:self.neg_off[k + 1]]
            if rng.random() < self.neg_frac:
                if len(neg) == 0:
                    continue
                label = 0.0
                neg_e = [int(i) for i in neg if self.has_expr[i]]
                if neg_e and rng.random() < self.expr_frac:
                    text = rng.choice(self.expr[self.vocab[rng.choice(neg_e)]])
                else:
                    text = self.vocab[int(rng.choice(neg))]
            else:
                if len(pos) == 0:
                    continue
                label, text = 1.0, self.vocab[int(rng.choice(pos))]
            break
        img, _ = _load_rgb(str(self.paths[k]))
        return self.full_transform(img), torch.tensor(label), text


class PresenceValDataset(Dataset):
    """presence の val (固定): val.json の [path, text, label, kind]。kind は "name" / "expr"。"""

    def __init__(self, index_dir: str, full_img_size: int = STEERVIT_IMG_SIZE):
        self.full_transform = _full_img_transform(full_img_size)
        self.items = json.load(open(os.path.join(index_dir, "val.json")))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple:
        path, text, label, _ = self.items[idx]
        img, _ = _load_rgb(path)
        return self.full_transform(img), torch.tensor(float(label)), text


def presence_collate(batch):
    imgs, labels, texts = zip(*batch)
    return torch.stack(imgs), torch.stack(labels), list(texts)


COCO_TRAIN_ANN  = os.path.join(COCO_ROOT, "annotations/instances_train2017.json")
COCO_VAL_ANN    = os.path.join(COCO_ROOT, "annotations/instances_val2017.json")
COCO_TRAIN_IMGS = os.path.join(COCO_ROOT, "train2017")
COCO_VAL_IMGS   = os.path.join(COCO_ROOT, "val2017")

_DATASET_BUILDERS = {
    "refcoco": lambda split, kw: RefCOCOLocalDataset(
        refcoco_dir=REFCOCO_DIR, split=split, **kw),
    "refcoco+": lambda split, kw: RefCOCOLocalDataset(
        refcoco_dir=REFCOCO_PLUS_DIR, split=split, **kw),
    "refcocog": lambda split, kw: RefCOCOLocalDataset(
        refcoco_dir=REFCOCOG_DIR, split=split, **kw),
    "vg": lambda split, kw: VGRegionDataset(split=split, **kw),
    "gqa": lambda split, kw: GQASceneGraphDataset(split=split, **kw),
    "lvis": lambda split, kw: DAMDataset(source="LVIS", split=split, **kw),
    "mapillary": lambda split, kw: DAMDataset(source="Mapillary", split=split, **kw),
    # COCO 2017 (visual prompt の学習・評価用。train=train2017 / val=val2017)
    "coco": lambda split, kw: COCODetDataset(
        ann_file=os.path.join(COCO_ROOT, f"annotations/instances_{'train' if split == 'train' else 'val'}2017.json"),
        image_dir=os.path.join(COCO_ROOT, f"{'train' if split == 'train' else 'val'}2017"), **kw),
}

# 複数データセットを束ねるプリセット
#   all      : 従来の学習構成 (README の既存結果)
#   steervit : SteerViT 論文の学習データに揃えた構成 (GQA なし、LVIS / Mapillary は DAM キャプション)
DATASET_PRESETS = {
    "all":      ["refcoco", "refcoco+", "refcocog", "vg", "gqa"],
    "steervit": ["refcoco", "refcoco+", "refcocog", "vg", "lvis", "mapillary"],
}

_ALL_DATASETS = DATASET_PRESETS["all"]


def build_loaders(
    dataset:        str           = "refcoco",
    full_img_size:  int           = STEERVIT_IMG_SIZE,
    batch_size:     int           = 128,
    val_batch_size: int           = 0,
    num_workers:    int           = 8,
    coco_root:      str           = COCO_ROOT,
    vg_root:        str           = VG_ROOT,
    gqa_root:       str           = GQA_ROOT,
    dam_root:       str           = DAM_ROOT,
    mapillary_root: str           = MAPILLARY_ROOT,
    max_train:      Optional[int] = None,
    max_val:        Optional[int] = None,
    seed:           int           = 42,
    fix_text:       bool          = False,
    with_index:     bool          = False,
    index_mode:     str           = "concat",
    vg_per_epoch:   Optional[int] = None,
    augment:        bool          = False,
):
    from torch.utils.data import DataLoader

    refcoco_dir = os.path.join(coco_root, "refcoco")
    refcoco_plus_dir = os.path.join(coco_root, "refcoco+")
    refcocog_dir = os.path.join(coco_root, "refcocog")
    train_ann  = os.path.join(coco_root, "annotations/instances_train2017.json")
    train_imgs = os.path.join(coco_root, "train2017")
    val_ann    = os.path.join(coco_root, "annotations/instances_val2017.json")
    val_imgs   = os.path.join(coco_root, "val2017")

    common_kw  = dict(full_img_size=full_img_size, seed=seed)
    refcoco_kw = {**common_kw, "fix_text": fix_text}

    builders = {
        "refcoco":  lambda split, kw: RefCOCOLocalDataset(refcoco_dir=refcoco_dir,      coco_root=coco_root, split=split, **kw),
        "refcoco+": lambda split, kw: RefCOCOLocalDataset(refcoco_dir=refcoco_plus_dir, coco_root=coco_root, split=split, **kw),
        "refcocog": lambda split, kw: RefCOCOLocalDataset(refcoco_dir=refcocog_dir,     coco_root=coco_root, split=split, **kw),
        "vg":       lambda split, kw: VGRegionDataset(vg_root=vg_root,   split=split, **kw),
        "gqa":      lambda split, kw: GQASceneGraphDataset(gqa_root=gqa_root, split=split, **kw),
        "lvis":      lambda split, kw: DAMDataset(source="LVIS", dam_root=dam_root, coco_root=coco_root, split=split, **kw),
        "mapillary": lambda split, kw: DAMDataset(source="Mapillary", dam_root=dam_root, mapillary_root=mapillary_root, split=split, **kw),
    }
    refcoco_builders = {"refcoco", "refcoco+", "refcocog"}

    def _build(name, split, max_s):
        kw = {**(refcoco_kw if name in refcoco_builders else common_kw), "max_samples": max_s}
        return builders[name](split, kw)

    if dataset == "coco":
        train_ds = COCODetDataset(ann_file=train_ann, image_dir=train_imgs, max_samples=max_train, **common_kw)
        val_ds   = COCODetDataset(ann_file=val_ann,   image_dir=val_imgs,   max_samples=max_val,   **common_kw)

    elif dataset in DATASET_PRESETS:
        all_names = DATASET_PRESETS[dataset]
        per_train = (max_train // len(all_names)) if max_train else None
        per_val   = (max_val   // len(all_names)) if max_val   else None
        train_ds  = ConcatDataset([_build(n, "train", per_train) for n in all_names])
        val_ds    = ConcatDataset([_build(n, "val",   per_val)   for n in all_names])

    elif dataset in builders:
        train_ds = _build(dataset, "train", max_train)
        val_ds   = _build(dataset, "val",   max_val)

    else:
        raise ValueError(f"Unknown dataset: {dataset!r}. Choose from {list(builders.keys()) + ['coco'] + list(DATASET_PRESETS)}")

    # VG の 1 epoch あたり件数の上限 (プリセット使用時のみ)
    train_sampler = None
    if vg_per_epoch:
        if not (dataset in DATASET_PRESETS and "vg" in DATASET_PRESETS[dataset]):
            raise ValueError("vg_per_epoch は vg を含むプリセット (all / steervit) でのみ使えます")
        vg_i = DATASET_PRESETS[dataset].index("vg")
        train_sampler = _CappedConcatSampler(train_ds, {vg_i: vg_per_epoch}, seed=seed)

    if augment:
        if with_index:
            raise ValueError("augment は teacher cache (with_index) と併用できません")
        train_ds = _AugmentWrapper(train_ds)

    if with_index:
        # concat: ConcatDataset の通し番号 (旧キャッシュ形式) / rows: TeacherRowIndex の行番号 (文単位)
        train_ds = _TeacherRowWrapper(train_ds) if index_mode == "rows" else _IndexedWrapper(train_ds)

    def collate(batch):
        full_imgs, bbox_rels, texts = zip(*batch)
        return torch.stack(full_imgs), torch.stack(bbox_rels), list(texts)

    def collate_with_idx(batch):
        full_imgs, bbox_rels, texts, idxs = zip(*batch)
        return torch.stack(full_imgs), torch.stack(bbox_rels), list(texts), torch.tensor(idxs)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=train_sampler is None, sampler=train_sampler,
        num_workers=num_workers, pin_memory=True,
        collate_fn=collate_with_idx if with_index else collate,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=val_batch_size or batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
        collate_fn=collate,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    train_loader, val_loader = build_loaders(dataset="all", batch_size=4, max_train=50, max_val=10)
    full_imgs, bbox_rels, texts = next(iter(train_loader))
    print(f"full_imgs: {full_imgs.shape}")
    print(f"bbox_rels: {bbox_rels.shape}  sample={bbox_rels[0]}")
    print(f"texts:     {texts}")
