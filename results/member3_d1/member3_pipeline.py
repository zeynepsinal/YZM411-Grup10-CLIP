"""YZM 411 Bilgisayarli Goru - Grup 10 (CLIP Zero-Shot Siniflandirma)
Uye 3 Deney Akisi:
  - Adim 5: Dil Etkisi (Turkce vs. Ingilizce zero-shot)
  - Adim 6: Dogrusal Baslik (L2-normalize CLIP ViT-B/16 gomme + dev-secimli LogisticRegression)
  - D1: Ornek Sayisi Deneyi (k = 1, 5, 20; sabit seed ve dondurulmus ayarlar)
  - Hata Incelemesi ve Sonraki Kontrol (outputs/errors/ kaydi + Flip TTA sonraki kontrol)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from transformers import CLIPModel, CLIPProcessor

MODEL_ID = "openai/clip-vit-base-patch16"
DEFAULT_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
D1_K_VALUES = (1, 5, 20)

# Food-101 101 sinifinin tamamini kapsayan Ingilizce -> Turkce ad eslesmesi.
# Uye 1'in sectigi 20 sinif hangisi olursa olsun otomatik eslesme saglar.
FOOD101_TR_MAP: dict[str, str] = {
    "apple_pie": "elmalı turta",
    "baby_back_ribs": "barbekü soslu kaburga",
    "baklava": "baklava",
    "beef_carpaccio": "dana carpaccio",
    "beef_tartare": "biftek tartar",
    "beet_salad": "pancar salatası",
    "beignets": "beignet hamur tatlısı",
    "bibimbap": "bibimbap",
    "bread_pudding": "ekmek pudingi",
    "breakfast_burrito": "kahvaltı burritosu",
    "bruschetta": "bruschetta",
    "caesar_salad": "sezar salata",
    "cannoli": "cannoli tatlısı",
    "caprese_salad": "caprese salatası",
    "carrot_cake": "havuçlu kek",
    "ceviche": "ceviche",
    "cheese_plate": "peynir tabağı",
    "cheesecake": "cheesecake",
    "chicken_curry": "köri soslu tavuk",
    "chicken_quesadilla": "tavuklu quesadilla",
    "chicken_wings": "tavuk kanat",
    "chocolate_cake": "çikolatalı pasta",
    "chocolate_mousse": "çikolatalı mus",
    "churros": "churros tatlısı",
    "clam_chowder": "istiridye çorbası",
    "club_sandwich": "kulüp sandviç",
    "crab_cakes": "yengeç köftesi",
    "creme_brulee": "krem brüle",
    "croque_madame": "croque madame tostu",
    "cup_cakes": "kapkek",
    "deviled_eggs": "baharatlı yumurta dolması",
    "donuts": "donut",
    "dumplings": "mantı",
    "edamame": "edamame",
    "eggs_benedict": "benedict usulü yumurta",
    "escargots": "salyangoz yemeği",
    "falafel": "falafel",
    "filet_mignon": "bonfile",
    "fish_and_chips": "balık ve patates kızartması",
    "foie_gras": "kaz ciğeri",
    "french_fries": "patates kızartması",
    "french_onion_soup": "Fransız soğan çorbası",
    "french_toast": "yumurtalı ekmek kızartması",
    "fried_calamari": "kalamar tava",
    "fried_rice": "kızarmış pilav",
    "frozen_yogurt": "dondurulmuş yoğurt",
    "garlic_bread": "sarımsaklı ekmek",
    "gnocchi": "gnocchi",
    "greek_salad": "Yunan salatası",
    "grilled_cheese_sandwich": "ızgara peynirli sandviç",
    "grilled_salmon": "ızgara somon",
    "guacamole": "guacamole",
    "gyoza": "gyoza mantısı",
    "hamburger": "hamburger",
    "hot_and_sour_soup": "acılı ekşili çorba",
    "hot_dog": "sosisli sandviç",
    "huevos_rancheros": "huevos rancheros",
    "hummus": "humus",
    "ice_cream": "dondurma",
    "lasagna": "lazanya",
    "lobster_bisque": "ıstakoz çorbası",
    "lobster_roll_sandwich": "ıstakozlu sandviç",
    "macaroni_and_cheese": "peynirli makarna",
    "macarons": "makaron",
    "miso_soup": "miso çorbası",
    "mussels": "midye",
    "nachos": "nachos",
    "omelette": "omlet",
    "onion_rings": "soğan halkası",
    "oysters": "istiridye",
    "pad_thai": "pad thai",
    "paella": "paella",
    "pancakes": "pankek",
    "panna_cotta": "panna cotta",
    "peking_duck": "Pekin ördeği",
    "pho": "pho çorbası",
    "pizza": "pizza",
    "pork_chop": "domuz pirzolası",
    "poutine": "poutine",
    "prime_rib": "antrikot rosto",
    "pulled_pork_sandwich": "didiklenmiş etli sandviç",
    "ramen": "ramen",
    "ravioli": "ravioli",
    "red_velvet_cake": "kırmızı kadife pasta",
    "risotto": "risotto",
    "samosa": "samosa böreği",
    "sashimi": "sashimi",
    "scallops": "deniz tarağı",
    "seaweed_salad": "deniz yosunu salatası",
    "shrimp_and_grits": "karidesli irmik lapası",
    "spaghetti_bolognese": "bolonez soslu spagetti",
    "spaghetti_carbonara": "karbonara spagetti",
    "spring_rolls": "Çin böreği",
    "steak": "biftek",
    "strawberry_shortcake": "çilekli pasta",
    "sushi": "suşi",
    "tacos": "tako",
    "takoyaki": "takoyaki",
    "tiramisu": "tiramisu",
    "tuna_tartare": "ton balığı tartar",
    "waffles": "waffle",
}


@dataclass(frozen=True)
class Sample:
    """Tek bir goruntu ornegi."""

    image_id: str
    path: Path
    label: str
    label_idx: int


@dataclass
class ExperimentRecord:
    """Ortak kayit bicimi: girdi + model/agirlik surumu + parametre + cikti + yorum."""

    adim: str
    girdi: str
    model_ve_agirlik_surumu: str
    parametre: dict[str, Any]
    cikti: dict[str, Any]
    yorum: str


def get_device_info() -> tuple[torch.device, str]:
    """Kullanilan donanimi (CPU/GPU) belirler ve okunabilir etiket dondurur."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        hw = f"GPU ({torch.cuda.get_device_name(0)})"
    else:
        device = torch.device("cpu")
        hw = f"CPU ({platform.processor() or platform.machine()})"
    return device, hw


def _resolve_image_path(raw_path: str, splits_dir: Path, data_root: Path | None) -> Path:
    """Goreceli veya mutlak goruntu yolunu cozer."""
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    if data_root is not None:
        candidate = data_root / p
        if candidate.exists():
            return candidate
    for base in (splits_dir, Path.cwd()):
        candidate = base / p
        if candidate.exists():
            return candidate
    return (data_root / p) if data_root is not None else p


def _extract_split_items(
    raw_split: Any,
    class_to_idx: dict[str, int],
    splits_dir: Path,
    data_root: Path | None,
) -> list[Sample]:
    """Liste veya {sinif: [yollar]} bicimindeki bolumu Sample listesine donusturur."""
    samples: list[Sample] = []
    if isinstance(raw_split, dict):
        for label, paths in raw_split.items():
            for idx, item in enumerate(paths):
                raw_path = item if isinstance(item, str) else item.get("path") or item.get("image_path")
                img_path = _resolve_image_path(raw_path, splits_dir, data_root)
                img_id = f"{label}/{img_path.name}" if isinstance(item, str) else str(item.get("id", f"{label}_{idx}"))
                samples.append(Sample(img_id, img_path, label, class_to_idx[label]))
        return samples

    if isinstance(raw_split, list):
        for idx, item in enumerate(raw_split):
            if not isinstance(item, dict):
                raise ValueError(f"Desteklenmeyen split ogesi (index={idx}): {type(item)}")
            raw_path = item.get("path") or item.get("image_path") or item.get("filepath") or item.get("file")
            label = item.get("label") or item.get("class") or item.get("class_name")
            if not raw_path or not label:
                raise ValueError(f"Eksik 'path' veya 'label' alani (index={idx}): {item}")
            img_path = _resolve_image_path(str(raw_path), splits_dir, data_root)
            img_id = str(item.get("image_id") or item.get("id") or f"{label}/{img_path.name}")
            samples.append(Sample(img_id, img_path, str(label), class_to_idx[str(label)]))
        return samples

    raise ValueError(f"Desteklenmeyen split yapisi: {type(raw_split)}")


def load_splits(
    splits_path: Path,
    data_root: Path | None = None,
    tr_map_override: dict[str, str] | None = None,
) -> tuple[int, list[str], dict[str, str], list[Sample], list[Sample], str]:
    """Uye 1'in split dosyasindan seed, 20 sinif, dev (400) ve test (1000) kumelerini yukler."""
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Split dosyasi bulunamadi: {splits_path}. Uye 1'in split dosya yolunu --splits-path ile verin."
        )

    raw_bytes = splits_path.read_bytes()
    split_hash = hashlib.sha256(raw_bytes).hexdigest()[:12]
    data = json.loads(raw_bytes.decode("utf-8"))

    seed = int(data.get("seed", 42))
    container = data.get("splits", data)
    raw_dev = container.get("dev") or container.get("val")
    raw_test = container.get("test") or container.get("kontrol")
    if raw_dev is None or raw_test is None:
        raise ValueError("Split dosyasinda 'dev' ve 'test' (veya 'kontrol') anahtarlari bulunamadi.")

    classes: list[str] = list(data.get("classes") or [])
    if not classes:
        if isinstance(raw_dev, dict):
            classes = sorted(raw_dev.keys())
        else:
            classes = sorted({str(x.get("label") or x.get("class") or x.get("class_name")) for x in raw_dev})

    if len(classes) != 20:
        raise ValueError(f"Tam olarak 20 sinif bekleniyordu, {len(classes)} sinif bulundu.")

    class_to_idx = {c: i for i, c in enumerate(classes)}
    dev_samples = _extract_split_items(raw_dev, class_to_idx, splits_path.parent, data_root)
    test_samples = _extract_split_items(raw_test, class_to_idx, splits_path.parent, data_root)

    if len(dev_samples) != 400 or len(test_samples) != 1000:
        print(f"[UYARI] Beklenen boyut dev=400/test=1000; yuklenen dev={len(dev_samples)}, test={len(test_samples)}")

    # Turkce sinif adlari: once overrides, sonra split dosyasi, sonra FOOD101_TR_MAP
    tr_names: dict[str, str] = {}
    file_tr_map = data.get("tr_classes", {})
    for cls in classes:
        if tr_map_override and cls in tr_map_override:
            tr_names[cls] = tr_map_override[cls]
        elif cls in file_tr_map:
            tr_names[cls] = file_tr_map[cls]
        elif cls in FOOD101_TR_MAP:
            tr_names[cls] = FOOD101_TR_MAP[cls]
        else:
            raise KeyError(f"'{cls}' sinifi icin Turkce ad bulunamadi; --tr-map-json ile saglayin.")

    return seed, classes, tr_names, dev_samples, test_samples, split_hash


def _to_tensor_features(output: Any) -> torch.Tensor:
    """transformers surumlerine uyumlu sekilde feature tensorunu cikarir."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    raise TypeError(f"Beklenmeyen CLIP cikti tipi: {type(output)}")


def _l2_normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def extract_image_embeddings(
    samples: list[Sample],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int = 32,
    flip: bool = False,
) -> np.ndarray:
    """CLIPProcessor ve model.eval() + inference_mode() ile L2-normalize gorsel gommeler cikarir."""
    model.eval()
    all_embeds: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]
            images: list[Image.Image] = []
            for sample in batch:
                if not sample.path.exists():
                    raise FileNotFoundError(f"Goruntu dosyasi bulunamadi: {sample.path}")
                with Image.open(sample.path) as img:
                    rgb = img.convert("RGB")
                    if flip:
                        rgb = rgb.transpose(Image.FLIP_LEFT_RIGHT)
                    images.append(rgb)

            inputs = processor(images=images, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device)
            feats = _to_tensor_features(model.get_image_features(pixel_values=pixel_values))
            feats = _l2_normalize(feats).cpu().numpy().astype(np.float32)
            all_embeds.append(feats)

    return np.vstack(all_embeds)


def load_or_extract_embeddings(
    cache_path: Path,
    split_hash: str,
    dev_samples: list[Sample],
    test_samples: list[Sample],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Dev ve test L2-normalize gorsel gommelerini onbellekten yukler veya cikarip kaydeder."""
    t0 = time.perf_counter()
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached.get("split_hash", "")) == split_hash:
            dev_emb = cached["dev_emb"]
            test_emb = cached["test_emb"]
            if len(dev_emb) == len(dev_samples) and len(test_emb) == len(test_samples):
                return dev_emb, test_emb, time.perf_counter() - t0

    dev_emb = extract_image_embeddings(dev_samples, model, processor, device, batch_size=batch_size)
    test_emb = extract_image_embeddings(test_samples, model, processor, device, batch_size=batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, split_hash=np.array(split_hash), dev_emb=dev_emb, test_emb=test_emb)
    return dev_emb, test_emb, time.perf_counter() - t0


def extract_text_embeddings(
    prompts: list[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
) -> np.ndarray:
    """CLIPProcessor ile metin istemlerini kodlar ve L2-normalize eder."""
    model.eval()
    with torch.inference_mode():
        inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        feats = _to_tensor_features(model.get_text_features(**inputs))
        feats = _l2_normalize(feats).cpu().numpy().astype(np.float32)
    return feats


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _zero_shot_predict(img_emb: np.ndarray, txt_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logits = 100.0 * (img_emb @ txt_emb.T)
    preds = np.argmax(logits, axis=1)
    return preds, logits


def run_step5_language_effect(
    classes: list[str],
    tr_names: dict[str, str],
    en_template: str,
    tr_template: str,
    dev_emb: np.ndarray,
    y_dev: np.ndarray,
    test_emb: np.ndarray,
    y_test: np.ndarray,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    model_version: str,
    hw: str,
) -> tuple[list[ExperimentRecord], dict[str, Any]]:
    """Adim 5: Ingilizce en iyi istem vs. Turkce karsiligi karsilastirmasi."""
    en_prompts = [en_template.format(c.replace("_", " ")) for c in classes]
    tr_prompts = [tr_template.format(tr_names[c]) for c in classes]

    t0 = time.perf_counter()
    en_txt = extract_text_embeddings(en_prompts, model, processor, device)
    en_dev_preds, _ = _zero_shot_predict(dev_emb, en_txt)
    en_test_preds, en_test_logits = _zero_shot_predict(test_emb, en_txt)
    en_dur = time.perf_counter() - t0

    t1 = time.perf_counter()
    tr_txt = extract_text_embeddings(tr_prompts, model, processor, device)
    tr_dev_preds, _ = _zero_shot_predict(dev_emb, tr_txt)
    tr_test_preds, tr_test_logits = _zero_shot_predict(test_emb, tr_txt)
    tr_dur = time.perf_counter() - t1

    en_dev_m = _compute_metrics(y_dev, en_dev_preds)
    en_test_m = _compute_metrics(y_test, en_test_preds)
    tr_dev_m = _compute_metrics(y_dev, tr_dev_preds)
    tr_test_m = _compute_metrics(y_test, tr_test_preds)

    # Sinif bazli dogruluk farki (TR - EN)
    per_class_diff: list[dict[str, Any]] = []
    for idx, cls in enumerate(classes):
        mask = y_test == idx
        en_acc = float(np.mean(en_test_preds[mask] == idx)) if np.any(mask) else 0.0
        tr_acc = float(np.mean(tr_test_preds[mask] == idx)) if np.any(mask) else 0.0
        per_class_diff.append({
            "class": cls,
            "tr_name": tr_names[cls],
            "en_acc": round(en_acc, 4),
            "tr_acc": round(tr_acc, 4),
            "diff_tr_minus_en": round(tr_acc - en_acc, 4),
        })
    per_class_diff.sort(key=lambda x: x["diff_tr_minus_en"])

    acc_diff = tr_test_m["accuracy"] - en_test_m["accuracy"]
    f1_diff = tr_test_m["macro_f1"] - en_test_m["macro_f1"]
    worst_classes = per_class_diff[:5]
    worst_str = ", ".join(f"{x['class']} ({x['diff_tr_minus_en']:+.2%})" for x in worst_classes[:3])

    rec_en = ExperimentRecord(
        adim="Adim 5 (EN Baz)",
        girdi=f"Food-101 20 sinif; dev={len(y_dev)}, test={len(y_test)}",
        model_ve_agirlik_surumu=model_version,
        parametre={"template": en_template, "lang": "en", "device": hw},
        cikti={
            "dev_accuracy": round(en_dev_m["accuracy"], 4),
            "dev_macro_f1": round(en_dev_m["macro_f1"], 4),
            "test_accuracy": round(en_test_m["accuracy"], 4),
            "test_macro_f1": round(en_test_m["macro_f1"], 4),
            "duration_sec": round(en_dur, 4),
        },
        yorum="Adim 3 en iyi Ingilizce sablonun dev ve kontrol kumesi olcumleri.",
    )
    rec_tr = ExperimentRecord(
        adim="Adim 5 (TR vs. EN)",
        girdi=f"Food-101 20 sinif Turkce adlari; dev={len(y_dev)}, test={len(y_test)}",
        model_ve_agirlik_surumu=model_version,
        parametre={"template": tr_template, "lang": "tr", "device": hw},
        cikti={
            "dev_accuracy": round(tr_dev_m["accuracy"], 4),
            "dev_macro_f1": round(tr_dev_m["macro_f1"], 4),
            "test_accuracy": round(tr_test_m["accuracy"], 4),
            "test_macro_f1": round(tr_test_m["macro_f1"], 4),
            "diff_acc_tr_minus_en": round(acc_diff, 4),
            "diff_f1_tr_minus_en": round(f1_diff, 4),
            "most_degraded_classes": worst_classes,
            "duration_sec": round(tr_dur, 4),
        },
        yorum=f"TR-EN dogruluk farki: {acc_diff:+.2%}. En cok bozulan siniflar: {worst_str}.",
    )

    artifacts = {
        "en_test_m": en_test_m,
        "tr_test_m": tr_test_m,
        "en_test_preds": en_test_preds,
        "tr_test_preds": tr_test_preds,
        "tr_test_logits": tr_test_logits,
        "en_test_logits": en_test_logits,
        "per_class_diff": per_class_diff,
    }
    return [rec_en, rec_tr], artifacts


def run_step6_linear_probe(
    dev_emb: np.ndarray,
    y_dev: np.ndarray,
    test_emb: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    c_grid: tuple[float, ...],
    best_zs_test_acc: float,
    model_version: str,
    hw: str,
) -> tuple[ExperimentRecord, LogisticRegression, float, dict[str, Any]]:
    """Adim 6: Yalnizca dev uzerinde 5-fold CV ile C secimi, ardindan test olcumu."""
    t0 = time.perf_counter()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_summary: list[dict[str, float]] = []

    best_c = c_grid[0]
    best_cv_acc = -1.0
    best_cv_f1 = -1.0

    for c_val in c_grid:
        fold_accs: list[float] = []
        fold_f1s: list[float] = []
        for tr_idx, va_idx in skf.split(dev_emb, y_dev):
            clf = LogisticRegression(C=c_val, max_iter=2000, random_state=seed)
            clf.fit(dev_emb[tr_idx], y_dev[tr_idx])
            va_preds = clf.predict(dev_emb[va_idx])
            fold_accs.append(float(accuracy_score(y_dev[va_idx], va_preds)))
            fold_f1s.append(float(f1_score(y_dev[va_idx], va_preds, average="macro", zero_division=0)))

        mean_acc = float(np.mean(fold_accs))
        mean_f1 = float(np.mean(fold_f1s))
        cv_summary.append({"C": c_val, "cv_acc": round(mean_acc, 4), "cv_macro_f1": round(mean_f1, 4)})
        if (mean_acc > best_cv_acc) or (np.isclose(mean_acc, best_cv_acc) and mean_f1 > best_cv_f1):
            best_c = c_val
            best_cv_acc = mean_acc
            best_cv_f1 = mean_f1

    # Dondurulmus C ile tum dev (400) uzerinde egit ve yalnizca bir kez test uzerinde olc
    final_clf = LogisticRegression(C=best_c, max_iter=2000, random_state=seed)
    final_clf.fit(dev_emb, y_dev)
    test_preds = final_clf.predict(test_emb)
    test_probs = final_clf.predict_proba(test_emb)
    test_m = _compute_metrics(y_test, test_preds)
    dur = time.perf_counter() - t0

    delta_vs_zs = test_m["accuracy"] - best_zs_test_acc
    record = ExperimentRecord(
        adim="Adim 6 (Linear Probe)",
        girdi=f"L2-normalize CLIP ViT-B/16 gorsel gommeler (dev={len(y_dev)}, test={len(y_test)})",
        model_ve_agirlik_surumu=f"{model_version} + sklearn.LogisticRegression",
        parametre={"selected_C": best_c, "c_grid": list(c_grid), "cv_folds": 5, "seed": seed, "device": hw},
        cikti={
            "dev_cv_accuracy": round(best_cv_acc, 4),
            "dev_cv_macro_f1": round(best_cv_f1, 4),
            "test_accuracy": round(test_m["accuracy"], 4),
            "test_macro_f1": round(test_m["macro_f1"], 4),
            "delta_vs_best_zs_acc": round(delta_vs_zs, 4),
            "cv_grid_results": cv_summary,
            "duration_sec": round(dur, 4),
        },
        yorum=f"Yalnizca dev CV ile C={best_c} donduruldu. En iyi zero-shot uzerindeki kontrol farki: {delta_vs_zs:+.2%}.",
    )
    return record, final_clf, best_c, {"test_preds": test_preds, "test_probs": test_probs, "test_m": test_m}


def _sample_k_per_class(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Sabit seed ile her siniftan deterministik olarak k ornek secer."""
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for cls_idx in np.unique(y):
        cls_indices = np.where(y == cls_idx)[0]
        if k >= len(cls_indices):
            selected.extend(cls_indices.tolist())
        else:
            chosen = rng.choice(cls_indices, size=k, replace=False)
            selected.extend(chosen.tolist())
    return np.array(sorted(selected), dtype=np.int64)


def run_d1_sample_count(
    dev_emb: np.ndarray,
    y_dev: np.ndarray,
    test_emb: np.ndarray,
    y_test: np.ndarray,
    frozen_c: float,
    seed: int,
    model_version: str,
    hw: str,
) -> list[ExperimentRecord]:
    """D1 Tek Degiskenli Deney: Diger tum ayarlar sabit, yalnizca k = 1, 5, 20."""
    records: list[ExperimentRecord] = []
    for k in D1_K_VALUES:
        t0 = time.perf_counter()
        sub_idx = _sample_k_per_class(y_dev, k=k, seed=seed)
        clf = LogisticRegression(C=frozen_c, max_iter=2000, random_state=seed)
        clf.fit(dev_emb[sub_idx], y_dev[sub_idx])
        dev_sub_preds = clf.predict(dev_emb[sub_idx])
        test_preds = clf.predict(test_emb)
        dur = time.perf_counter() - t0

        dev_sub_m = _compute_metrics(y_dev[sub_idx], dev_sub_preds)
        test_m = _compute_metrics(y_test, test_preds)
        records.append(
            ExperimentRecord(
                adim=f"D1 (k={k})",
                girdi=f"Sinif basina k={k} dev ornegi (toplam {len(sub_idx)}), test={len(y_test)}",
                model_ve_agirlik_surumu=f"{model_version} + sklearn.LogisticRegression",
                parametre={"k_per_class": k, "frozen_C": frozen_c, "seed": seed, "device": hw},
                cikti={
                    "dev_subset_train_accuracy": round(dev_sub_m["accuracy"], 4),
                    "test_accuracy": round(test_m["accuracy"], 4),
                    "test_macro_f1": round(test_m["macro_f1"], 4),
                    "duration_sec": round(dur, 4),
                },
                yorum=f"k={k} ile kontrol Accuracy={test_m['accuracy']:.2%}, macro-F1={test_m['macro_f1']:.2%}.",
            )
        )
    return records


def run_error_analysis_and_next_check(
    test_samples: list[Sample],
    classes: list[str],
    y_test: np.ndarray,
    lp_preds: np.ndarray,
    lp_probs: np.ndarray,
    tr_preds: np.ndarray,
    test_emb: np.ndarray,
    frozen_clf: LogisticRegression,
    frozen_c: float,
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
    batch_size: int,
    errors_dir: Path,
    model_version: str,
    hw: str,
    max_saved_errors: int = 4,
) -> tuple[list[dict[str, Any]], ExperimentRecord]:
    """Kontrol kumesinden hata orneklerini outputs/errors/ altina kaydeder ve Flip TTA sonraki kontrolunu calistirir."""
    errors_dir.mkdir(parents=True, exist_ok=True)

    # Yuksek guvenle yanlis tahmin edilen Linear Probe hatalarini ve TR zero-shot hatalarini sec
    lp_wrong_idx = np.where(lp_preds != y_test)[0]
    tr_wrong_idx = np.where(tr_preds != y_test)[0]

    selected_indices: list[tuple[int, str]] = []
    if len(lp_wrong_idx) > 0:
        confidences = np.max(lp_probs[lp_wrong_idx], axis=1)
        order = np.argsort(-confidences)
        for i in order[: max_saved_errors // 2]:
            selected_indices.append((int(lp_wrong_idx[i]), "linear_probe"))
    for idx in tr_wrong_idx:
        if len(selected_indices) >= max_saved_errors:
            break
        if all(s_idx != int(idx) for s_idx, _ in selected_indices):
            selected_indices.append((int(idx), "tr_zeroshot"))

    error_records: list[dict[str, Any]] = []
    for err_no, (idx, source) in enumerate(selected_indices, start=1):
        sample = test_samples[idx]
        pred_idx = int(lp_preds[idx] if source == "linear_probe" else tr_preds[idx])
        true_lbl = classes[int(y_test[idx])]
        pred_lbl = classes[pred_idx]
        out_name = f"err_{err_no}_{source}_true-{true_lbl}_pred-{pred_lbl}_{sample.path.name}"
        out_path = errors_dir / out_name
        shutil.copy2(sample.path, out_path)
        error_records.append({
            "error_no": err_no,
            "source": source,
            "image_id": sample.image_id,
            "original_filename": sample.path.name,
            "saved_path": str(out_path.as_posix()),
            "true_label": true_lbl,
            "predicted_label": pred_lbl,
            "lp_pred_confidence": round(float(np.max(lp_probs[idx])), 4),
        })

    # Sonraki Kontrol: Dondurulmus Linear Probe uzerinde Yatay Cevirme TTA (Original + Flip ortalama L2 gommesi)
    t0 = time.perf_counter()
    flip_test_emb = extract_image_embeddings(
        test_samples, model, processor, device, batch_size=batch_size, flip=True
    )
    tta_emb = test_emb + flip_test_emb
    tta_emb = tta_emb / np.linalg.norm(tta_emb, axis=1, keepdims=True).clip(min=1e-12)
    tta_preds = frozen_clf.predict(tta_emb)
    tta_m = _compute_metrics(y_test, tta_preds)
    base_m = _compute_metrics(y_test, lp_preds)
    dur = time.perf_counter() - t0

    next_check_record = ExperimentRecord(
        adim="Hata Incelemesi - Sonraki Kontrol (Flip TTA)",
        girdi=f"Ayni kontrol kumesi (test={len(y_test)}); orijinal + yatay cevrilmis gomme ortalamasi",
        model_ve_agirlik_surumu=f"{model_version} + dondurulmus Linear Probe (C={frozen_c})",
        parametre={"frozen_C": frozen_c, "tta": "horizontal_flip_avg", "device": hw},
        cikti={
            "test_accuracy": round(tta_m["accuracy"], 4),
            "test_macro_f1": round(tta_m["macro_f1"], 4),
            "delta_vs_step6_acc": round(tta_m["accuracy"] - base_m["accuracy"], 4),
            "delta_vs_step6_f1": round(tta_m["macro_f1"] - base_m["macro_f1"], 4),
            "duration_sec": round(dur, 4),
        },
        yorum=(
            "Kadraj ve yonelim kaynakli sinir hatalarini azaltmak icin dondurulmus C uzerinde "
            f"Yatay Cevirme TTA uygulandi (Accuracy farki: {tta_m['accuracy'] - base_m['accuracy']:+.2%})."
        ),
    )
    return error_records, next_check_record


def write_results_markdown(
    results_md_path: Path,
    records: list[ExperimentRecord],
    en_template: str,
    tr_template: str,
) -> None:
    """Olculen sonuclari docs/results_member3.md tablosuna yazar."""
    by_step = {r.adim: r for r in records}

    def fmt(val: float | None) -> str:
        return f"{val * 100:.2f}%" if val is not None else "TBD"

    r_en = by_step["Adim 5 (EN Baz)"]
    r_tr = by_step["Adim 5 (TR vs. EN)"]
    r_lp = by_step["Adim 6 (Linear Probe)"]
    r_d1_1 = by_step["D1 (k=1)"]
    r_d1_5 = by_step["D1 (k=5)"]
    r_d1_20 = by_step["D1 (k=20)"]
    r_nc = by_step["Hata Incelemesi - Sonraki Kontrol (Flip TTA)"]

    lines = [
        "# Üye 3 – Deney Sonuçları Tablosu",
        "",
        "| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |",
        "|---|---|---|---|---|---|---|",
        f"| Adım 5 (Baz - EN) | CLIP ViT-B/16 Zero-Shot (`{en_template}`) | Accuracy / macro-F1 | Baz çizgi (Adım 3) | {fmt(r_en.cikti['dev_accuracy'])} / {fmt(r_en.cikti['dev_macro_f1'])} | {fmt(r_en.cikti['test_accuracy'])} / {fmt(r_en.cikti['test_macro_f1'])} | Süre: {r_en.cikti['duration_sec']:.2f}s |",
        f"| Adım 5 (TR vs. EN) | CLIP ViT-B/16 Zero-Shot Türkçe (`{tr_template}`) | Accuracy / macro-F1 | EN'e göre 15–30 puan düşüş | {fmt(r_tr.cikti['dev_accuracy'])} / {fmt(r_tr.cikti['dev_macro_f1'])} | {fmt(r_tr.cikti['test_accuracy'])} / {fmt(r_tr.cikti['test_macro_f1'])} | TR-EN farkı: {r_tr.cikti['diff_acc_tr_minus_en']*100:+.2f} puan; Süre: {r_tr.cikti['duration_sec']:.2f}s |",
        f"| Adım 6 | Linear Probe (`C={r_lp.parametre['selected_C']}`, dev 5-fold CV, k=20/sınıf) | Accuracy / macro-F1 | En iyi ZS'den +5–10 puan yüksek | {fmt(r_lp.cikti['dev_cv_accuracy'])} / {fmt(r_lp.cikti['dev_cv_macro_f1'])} | {fmt(r_lp.cikti['test_accuracy'])} / {fmt(r_lp.cikti['test_macro_f1'])} | En iyi ZS farkı: {r_lp.cikti['delta_vs_best_zs_acc']*100:+.2f} puan; Süre: {r_lp.cikti['duration_sec']:.2f}s |",
        f"| D1 (`k=1`) | Linear Probe (`C={r_d1_1.parametre['frozen_C']}`, k=1/sınıf, toplam 20 dev) | Accuracy / macro-F1 | ZS sınırında/gerisinde | {fmt(r_d1_1.cikti['dev_subset_train_accuracy'])} (eğitim alt kümesi) | {fmt(r_d1_1.cikti['test_accuracy'])} / {fmt(r_d1_1.cikti['test_macro_f1'])} | Süre: {r_d1_1.cikti['duration_sec']:.2f}s |",
        f"| D1 (`k=5`) | Linear Probe (`C={r_d1_5.parametre['frozen_C']}`, k=5/sınıf, toplam 100 dev) | Accuracy / macro-F1 | k=1'e göre +15–25 puan sıçrama | {fmt(r_d1_5.cikti['dev_subset_train_accuracy'])} (eğitim alt kümesi) | {fmt(r_d1_5.cikti['test_accuracy'])} / {fmt(r_d1_5.cikti['test_macro_f1'])} | Süre: {r_d1_5.cikti['duration_sec']:.2f}s |",
        f"| D1 (`k=20`) | Linear Probe (`C={r_d1_20.parametre['frozen_C']}`, k=20/sınıf, toplam 400 dev) | Accuracy / macro-F1 | k=5'e göre +5–10 puan artış | {fmt(r_lp.cikti['dev_cv_accuracy'])} / {fmt(r_lp.cikti['dev_cv_macro_f1'])} | {fmt(r_d1_20.cikti['test_accuracy'])} / {fmt(r_d1_20.cikti['test_macro_f1'])} | Süre: {r_d1_20.cikti['duration_sec']:.2f}s |",
        f"| Hata İncelemesi – Sonraki Kontrol | Dondurulmuş Linear Probe (`C={r_nc.parametre['frozen_C']}`) + Yatay Çevirme TTA | Accuracy / macro-F1 | Kadraj hatalarında +0.5–2.0 puan iyileşme | - (Aynı dondurulmuş başlık) | {fmt(r_nc.cikti['test_accuracy'])} / {fmt(r_nc.cikti['test_macro_f1'])} | Adım 6 farkı: {r_nc.cikti['delta_vs_step6_acc']*100:+.2f} puan; Süre: {r_nc.cikti['duration_sec']:.2f}s |",
        "",
    ]
    results_md_path.parent.mkdir(parents=True, exist_ok=True)
    results_md_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YZM 411 Grup 10 - Uye 3 Deney Pipeline")
    parser.add_argument("--splits-path", type=Path, default=Path("results/member3_d1/splits.json"), help="Uye 1 split JSON yolu")
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Food-101 goruntulerinin kok dizini")
    parser.add_argument("--tr-map-json", type=Path, default=None, help="Opsiyonel ozel EN->TR sinif esleme JSON dosyasi")
    parser.add_argument("--en-template", type=str, default="{}", help="Adim 3 en iyi Ingilizce sablon")
    parser.add_argument("--tr-template", type=str, default="{}", help="Adim 5 Turkce karsilik sablon")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cache-path", type=Path, default=Path("outputs/cache/clip_vitb16_embeddings.npz"))
    parser.add_argument("--errors-dir", type=Path, default=Path("results/member3_d1/errors"))
    parser.add_argument("--log-json", type=Path, default=Path("results/member3_d1/member3_run_log.json"))
    parser.add_argument("--write-results-md", action="store_true", help="Olculen degerleri results/member3_d1/results_member3.md dosyasina yazar")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tr_override = json.loads(args.tr_map_json.read_text(encoding="utf-8")) if args.tr_map_json else None

    seed, classes, tr_names, dev_samples, test_samples, split_hash = load_splits(
        args.splits_path, data_root=args.data_root, tr_map_override=tr_override
    )
    device, hw = get_device_info()
    model_version = f"{MODEL_ID} (transformers=={transformers.__version__}, torch=={torch.__version__})"

    print(f"Donanim: {hw} | Seed: {seed} | Sinif: {len(classes)} | Dev: {len(dev_samples)} | Test: {len(test_samples)}")
    t_load = time.perf_counter()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device)
    model.eval()
    print(f"Model yukleme suresi: {time.perf_counter() - t_load:.2f}s")

    dev_emb, test_emb, emb_dur = load_or_extract_embeddings(
        args.cache_path, split_hash, dev_samples, test_samples, model, processor, device, args.batch_size
    )
    print(f"Gorsel gomme hazirlama suresi: {emb_dur:.2f}s")

    y_dev = np.array([s.label_idx for s in dev_samples], dtype=np.int64)
    y_test = np.array([s.label_idx for s in test_samples], dtype=np.int64)

    step5_records, step5_art = run_step5_language_effect(
        classes, tr_names, args.en_template, args.tr_template,
        dev_emb, y_dev, test_emb, y_test, model, processor, device, model_version, hw,
    )
    best_zs_test_acc = max(step5_art["en_test_m"]["accuracy"], step5_art["tr_test_m"]["accuracy"])

    step6_record, frozen_clf, frozen_c, step6_art = run_step6_linear_probe(
        dev_emb, y_dev, test_emb, y_test, seed, DEFAULT_C_GRID, best_zs_test_acc, model_version, hw
    )

    d1_records = run_d1_sample_count(
        dev_emb, y_dev, test_emb, y_test, frozen_c, seed, model_version, hw
    )

    error_records, next_check_record = run_error_analysis_and_next_check(
        test_samples, classes, y_test, step6_art["test_preds"], step6_art["test_probs"],
        step5_art["tr_test_preds"], test_emb, frozen_clf, frozen_c, model, processor,
        device, args.batch_size, args.errors_dir, model_version, hw,
    )

    all_records = [*step5_records, step6_record, *d1_records, next_check_record]
    for rec in all_records:
        print(f"\n[{rec.adim}]")
        print(f"  Girdi   : {rec.girdi}")
        print(f"  Model   : {rec.model_ve_agirlik_surumu}")
        print(f"  Param   : {rec.parametre}")
        print(f"  Cikti   : {rec.cikti}")
        print(f"  Yorum   : {rec.yorum}")

    payload = {
        "hardware": hw,
        "seed": seed,
        "split_hash": split_hash,
        "embedding_extraction_sec": round(emb_dur, 4),
        "experiments": [asdict(r) for r in all_records],
        "error_examples": error_records,
    }
    args.log_json.parent.mkdir(parents=True, exist_ok=True)
    args.log_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.write_results_md:
        write_results_markdown(Path("results/member3_d1/results_member3.md"), all_records, args.en_template, args.tr_template)


if __name__ == "__main__":
    main()
