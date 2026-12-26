"""Data cleaning pipeline for Tunisian real-estate listings."""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
import pandas as pd

from house_price_prediction.data.dataset import Dataset
from house_price_prediction.utils.logger import get_logger
from house_price_prediction.utils.text_extractor import TextExtractor

logger = get_logger(__name__)

DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "prix_dt": (50_000, 10_000_000),
    "prix_m2": (300, 15_000),
    "surface_m2": (30, 2_500),
    "nb_chambres": (0, 10),
    "nb_salles_bain": (0, 8),
}

RESIDENTIAL_TYPES = {"appartement", "maison_villa", "duplex", "studio", "maison", "villa"}

ORIGIN_PRIORITY = {
    "live": 3,
    "yahyahouimdi": 2,
    "chebil_ilef": 1,
}

S_PLUS_N_TITLE = r"\bs\s*\+?\s*(\d)\b"

HOME_WORDS = (
    r"appart|\bs\s*\+?\s*\d\b|studio|duplex|triplex|villa|maison|\bdar\b|"
    r"[ée]tage de villa|\brez\b|\brdc\b|b[âa]tis?\b|منزل|شقة|فيلا|دار|طابق"
)


def is_placeholder_price(value: float | int | None) -> bool:
    """Detect dummy prices such as 1 111 000, 111 111, 1 234 567, 999 999."""
    if pd.isna(value):
        return False
    digits = str(int(round(float(value)))).rstrip("0")
    return len(digits) >= 4 and (
        len(set(digits)) == 1
        or digits in "123456789"
        or digits in "987654321"
    )


def _norm_key_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = TextExtractor.strip_accents(str(value).lower())
    text = re.sub(r"[’'`\-_,./()]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _iqr_outlier_mask(series: pd.Series, k: float = 2.5) -> pd.Series:
    valid = series.dropna()
    if len(valid) < 10:
        return pd.Series(False, index=series.index)
    q1 = valid.quantile(0.25)
    q3 = valid.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        return pd.Series(False, index=series.index)
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return ((series < lower) | (series > upper)).fillna(False)


class DataCleaner:
    """Cleans raw listing DataFrames while recording a step-by-step audit report."""

    def __init__(self, bounds: Optional[dict[str, tuple[float, float]]] = None) -> None:
        self.bounds: dict[str, tuple[float, float]] = {**DEFAULT_BOUNDS, **(bounds or {})}
        self.report_lines: list[str] = []

    def _note(self, msg: str) -> None:
        self.report_lines.append(msg)
        logger.info(msg)

    def clean(self, dataset: Dataset) -> pd.DataFrame:
        """Convenience wrapper calling dataset.to_dataframe(include_origin=True)."""
        return self.clean_dataframe(dataset.to_dataframe(include_origin=True))

    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run all cleaning steps and return a cleaned DataFrame."""
        self.report_lines = []
        out = df.copy()
        self._note(f"Initial rows: {len(out)}")

        # 1) Normalize source & type_transaction; keep vente only
        if "source" in out.columns:
            out["source"] = out["source"].astype("string").str.strip().str.lower()
        if "type_transaction" in out.columns:
            out["type_transaction"] = out["type_transaction"].astype("string").str.strip().str.lower()
            before = len(out)
            out = out[out["type_transaction"] == "vente"].copy()
            self._note(f"1) Kept vente only: dropped {before - len(out)}, remaining {len(out)}")
        else:
            self._note("1) Column type_transaction missing; skipped filter")

        # 2) Drop non-residential / multi-unit / buyer-search rows (TITLE only; keep empty titles)
        if "titre" in out.columns:
            titre_lower = out["titre"].fillna("").astype(str).str.lower()
            has_title = titre_lower.str.strip() != ""
            rules = {
                "immeuble": (
                    titre_lower.str.contains(r"\bimmeubles?\b|\bbloc\b|عمارة", regex=True)
                    & ~titre_lower.str.contains(r"appartement|\bs\s*\+?\s*\d\b|studio|duplex|شقة", regex=True)
                ),
                "terrain": (
                    titre_lower.str.contains(r"\bterrains?\b|\blots?\b|أرض|ارض", regex=True)
                    & ~titre_lower.str.contains(HOME_WORDS, regex=True)
                    & ~titre_lower.str.contains(r"ارضي|أرضي", regex=True)
                ),
                "commercial": (
                    titre_lower.str.contains(
                        r"\blocal\b|\bbureaux?\b|fonds de commerce|\bd[ée]p[oô]ts?\b|"
                        r"bureautique|\bmagasin\b|\bhangar\b|\busine\b|محل",
                        regex=True,
                    )
                    & ~titre_lower.str.contains(r"appartement|villa|maison|studio|\bs\s*\+?\s*\d\b|شقة|فيلا|منزل", regex=True)
                ),
                "multi-unit": (
                    titre_lower.apply(lambda t: len(set(re.findall(S_PLUS_N_TITLE, t))) >= 2)
                    & titre_lower.str.contains(
                        r"promot|des\s+(?:appart|s\s*\+?\s*\d)|appartements|plusieurs|"
                        r"\bs\s*\+?\s*\d\s*(?:/|\||,|&|-|et)\s*s\s*\+?\s*\d|"
                        r"\bs\s*\+?\s*\d\s+s\s*\+?\s*\d",
                        regex=True,
                    )
                    & ~titre_lower.str.contains(r"villa|duplex|triplex|maison", regex=True)
                ),
                "recherche": titre_lower.str.contains(
                    r"\brecherch\w*|\bcherche\b|achat comptant|نبحث|نشري",
                    regex=True,
                ),
            }
            non_home = pd.Series(False, index=out.index)
            for label, mask in rules.items():
                hit = has_title & mask
                newly = (hit & ~non_home).sum()
                if newly:
                    self._note(f"2) Non-home ({label}): {newly} dropped")
                non_home |= hit
            out = out[~non_home].copy()
            self._note(f"2) Total non-residential/multi-unit dropped: {int(non_home.sum())}, remaining {len(out)}")

        # 3) Remove missing IDs & duplicate (id) rows
        if "id" in out.columns:
            out["id"] = out["id"].astype("string").str.strip()
            missing_id = out["id"].isna() | (out["id"] == "")
            n_missing = int(missing_id.sum())
            out = out[~missing_id].copy()
            before_dup = len(out)
            out = out.drop_duplicates(subset=["id"], keep="first").copy()
            self._note(
                f"3) Dropped {n_missing} missing-ID rows and {before_dup - len(out)} duplicate IDs, "
                f"remaining {len(out)}"
            )

        # Ensure numeric columns exist as numeric dtype
        for col in ("prix_dt", "surface_m2", "nb_pieces", "nb_chambres", "nb_salles_bain"):
            if col in out.columns:
                out[col] = pd.to_numeric(out[col], errors="coerce")

        price_lo, price_hi = self.bounds["prix_dt"]
        m2_lo, m2_hi = self.bounds["prix_m2"]

        # 4) Fix prices written in thousands (50..999 DT) & reject placeholder prices
        if "prix_dt" in out.columns:
            out["prix_dt_original"] = out["prix_dt"]
            if "type_bien" in out.columns:
                is_res = out["type_bien"].fillna("").astype(str).str.strip().str.lower().isin(RESIDENTIAL_TYPES)
            else:
                is_res = pd.Series(True, index=out.index)

            in_thousands = out["prix_dt"].between(50, 999) & is_res
            scaled = out["prix_dt"] * 1000
            if "surface_m2" in out.columns:
                scaled_m2 = scaled / out["surface_m2"]
                m2_ok = out["surface_m2"].isna() | scaled_m2.between(m2_lo, m2_hi)
            else:
                m2_ok = pd.Series(True, index=out.index)
            scaled_ok = in_thousands & scaled.between(price_lo, price_hi) & m2_ok
            scaled_bad = in_thousands & ~scaled_ok

            out.loc[scaled_ok, "prix_dt"] = scaled[scaled_ok]
            out.loc[scaled_bad, "prix_dt"] = np.nan

            placeholder = out["prix_dt"].apply(is_placeholder_price)
            out.loc[placeholder, "prix_dt"] = np.nan
            self._note(
                f"4) Thousands heuristic: {int(scaled_ok.sum())} scaled x1000, {int(scaled_bad.sum())} invalidated; "
                f"placeholder prices invalidated: {int(placeholder.sum())}"
            )

        # 5) Enforce explicit bounds -> invalidate out-of-bounds to NaN
        for col in ("prix_dt", "surface_m2", "nb_chambres", "nb_salles_bain"):
            if col not in out.columns or col not in self.bounds:
                continue
            lo, hi = self.bounds[col]
            bad = out[col].notna() & ((out[col] < lo) | (out[col] > hi))
            if bad.any():
                out.loc[bad, col] = np.nan
            self._note(f"5) Bounds {col} [{lo} ; {hi}]: {int(bad.sum())} invalidated")

        # 6) Compute prix_m2 and enforce price/m2 bounds
        if "prix_dt" in out.columns and "surface_m2" in out.columns:
            out["prix_m2"] = np.where(
                out["prix_dt"].notna() & out["surface_m2"].notna() & (out["surface_m2"] > 0),
                out["prix_dt"] / out["surface_m2"],
                np.nan,
            )
            too_low = out["prix_m2"].notna() & (out["prix_m2"] < m2_lo)
            too_high = out["prix_m2"].notna() & (out["prix_m2"] > m2_hi)
            out.loc[too_low, "surface_m2"] = np.nan
            out.loc[too_high, "prix_dt"] = np.nan
            out.loc[too_low | too_high, "prix_m2"] = np.nan
            self._note(
                f"6) prix_m2 bounds [{m2_lo} ; {m2_hi}]: "
                f"{int(too_low.sum())} surfaces invalidated (<{m2_lo}), "
                f"{int(too_high.sum())} prices invalidated (>{m2_hi})"
            )

        # 7) Mask PII in text columns and assert zero unmasked emails/phones remain
        for col in ("titre", "description_brute"):
            if col not in out.columns:
                continue
            out[col] = out[col].apply(lambda v: TextExtractor.mask_pii(str(v)) if pd.notna(v) else v)
            remaining = int(out[col].apply(lambda v: TextExtractor.has_pii(str(v)) if pd.notna(v) else False).sum())
            assert remaining == 0, f"Unmasked PII detected in {col}: {remaining} row(s)"
        self._note("7) PII masked and verified clean in titre and description_brute")

        # 8) Cross-source & intra-source deduplication (prefer live > yahyahouimdi > chebil_ilef, richer row)
        out = self._deduplicate(out)

        # 9) Flag statistical outliers (IQR x 2.5 within type_bien)
        if "prix_m2" in out.columns:
            if "type_bien" in out.columns:
                flags = (
                    out.groupby("type_bien", dropna=False, group_keys=False)["prix_m2"]
                    .apply(lambda s: _iqr_outlier_mask(s, k=2.5))
                    .reindex(out.index, fill_value=False)
                )
            else:
                flags = _iqr_outlier_mask(out["prix_m2"], k=2.5)
            out["outlier_prix_m2"] = flags.astype("Int64")
            out.loc[flags, "prix_m2"] = np.nan
            self._note(f"9) Statistical outliers flagged (IQR x2.5 within type_bien): {int(flags.sum())}")

        return out.reset_index(drop=True)

    def _row_rank(self, df: pd.DataFrame) -> pd.DataFrame:
        if "data_origin" in df.columns:
            origin_rank = df["data_origin"].astype("string").str.strip().str.lower().map(ORIGIN_PRIORITY).fillna(0)
        else:
            origin_rank = pd.Series(0, index=df.index)

        rich_cols = [
            c for c in ("url", "titre", "ville", "surface_m2", "nb_chambres", "nb_salles_bain", "etage", "description_brute", "date_publication")
            if c in df.columns
        ]
        completeness = df[rich_cols].notna().sum(axis=1) if rich_cols else pd.Series(0, index=df.index)
        if "titre" in df.columns:
            completeness = completeness + (df["titre"].fillna("").astype(str).str.strip() != "").astype(int)
        if "url" in df.columns:
            completeness = completeness + (df["url"].fillna("").astype(str).str.strip() != "").astype(int)
        if "date_publication" in df.columns:
            completeness = completeness + (df["date_publication"].fillna("").astype(str).str.strip() != "").astype(int)

        return pd.DataFrame({"_origin_rank": origin_rank, "_completeness": completeness}, index=df.index)

    def _deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        work = df.copy()
        ranks = self._row_rank(work)
        work["_origin_rank"] = ranks["_origin_rank"]
        work["_completeness"] = ranks["_completeness"]
        work = work.sort_values(["_origin_rank", "_completeness"], ascending=[False, False])

        # Exact normalized content dedup
        content_cols = []
        for col in ("source", "titre", "gouvernorat", "ville", "surface_m2", "prix_dt", "nb_chambres", "nb_salles_bain"):
            if col in work.columns:
                cname = f"_k_{col}"
                if col in ("source", "titre", "gouvernorat", "ville"):
                    work[cname] = work[col].apply(_norm_key_text)
                else:
                    work[cname] = work[col].round(0)
                content_cols.append(cname)

        # Avoid collapsing legacy rows that all have empty titles + empty city/price
        if content_cols:
            has_content = work["_k_prix_dt"].notna() & work["_k_surface_m2"].notna() if ("_k_prix_dt" in work.columns and "_k_surface_m2" in work.columns) else pd.Series(True, index=work.index)
            if "_k_titre" in work.columns:
                has_content = has_content & (work["_k_titre"] != "")
            exact_dup = has_content & work.duplicated(subset=content_cols, keep="first")
            n_exact = int(exact_dup.sum())
            work = work[~exact_dup].copy()
        else:
            n_exact = 0

        # Fallback cross-source & intra-source dedup:
        # (gouvernorat, type_bien, round(prix_dt), round(surface_m2)) with compatible nb_chambres & ville
        needed = [c for c in ("gouvernorat", "type_bien", "prix_dt", "surface_m2") if c in work.columns]
        drop_idx: list = []
        if len(needed) == 4:
            work["_fk_gouv"] = work["gouvernorat"].apply(_norm_key_text)
            work["_fk_type"] = work["type_bien"].apply(_norm_key_text)
            work["_fk_prix"] = work["prix_dt"].round(0)
            work["_fk_surf"] = work["surface_m2"].round(0)
            valid_fk = (
                (work["_fk_gouv"] != "")
                & (work["_fk_type"] != "")
                & work["_fk_prix"].notna()
                & work["_fk_surf"].notna()
            )
            grouped = work.loc[valid_fk].groupby(["_fk_gouv", "_fk_type", "_fk_prix", "_fk_surf"], sort=False)
            for _, group in grouped:
                if len(group) < 2:
                    continue
                kept: list = []
                for idx, row in group.iterrows():
                    ch_r = row.get("nb_chambres") if "nb_chambres" in work.columns else np.nan
                    vi_r = _norm_key_text(row.get("ville")) if "ville" in work.columns else ""
                    matched = False
                    for k in kept:
                        ch_k = work.at[k, "nb_chambres"] if "nb_chambres" in work.columns else np.nan
                        vi_k = _norm_key_text(work.at[k, "ville"]) if "ville" in work.columns else ""
                        ch_ok = pd.isna(ch_r) or pd.isna(ch_k) or (ch_r == ch_k)
                        vi_ok = (not vi_r) or (not vi_k) or (vi_r == vi_k)
                        if ch_ok and vi_ok:
                            matched = True
                            break
                    if matched:
                        drop_idx.append(idx)
                    else:
                        kept.append(idx)

            if drop_idx:
                work = work.drop(index=drop_idx)

        helper_cols = [c for c in work.columns if c.startswith("_k_") or c.startswith("_fk_") or c in ("_origin_rank", "_completeness")]
        work = work.drop(columns=helper_cols)
        self._note(
            f"8) Deduplicated: {n_exact} exact content, {len(drop_idx)} fallback key "
            f"(total dropped {before - len(work)}), remaining {len(work)}"
        )
        return work

    def get_report(self) -> str:
        """Return the cleaning audit report as a formatted string."""
        return "\n".join(self.report_lines)
