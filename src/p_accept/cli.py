"""Command-line interface for P-Accept: fetch-refs, blind, evaluate, calibrate, report."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from p_accept.blind import (
    RawPaper,
    _strip_preamble_keep_from_abstract,
    blind_paper,
    blind_pdf_file,
    compute_equalized_cohort_budget,
    create_sealed_pool,
    render_blind_page_montages,
)
from p_accept.calibration import (
    DEFAULT_FORWARD_YEAR_RECENCY_OFFSET,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_V2,
    PriorAdjustedCalibrator,
    apply_stage2_strong_accept_gate,
    classify_positioning,
    predict_fused_with_ci,
)
from p_accept.dossier import (
    TechnicalDossier,
    aggregate_stage_a_veto_and_champion,
    extract_dossier,
)
from p_accept.evaluators import BaseOfflineEvaluator, CheckpointStore, create_evaluator
from p_accept.fetchers.datasets import _pinned_source
from p_accept.fetchers import (
    extract_candidate_topic_query,
    fetch_arxiv_references,
    fetch_openalex_references,
    fetch_venue_references,
    load_local_pdf_dir,
    suggest_same_field_papers,
)
from p_accept.oral import (
    AWARD_QUOTA,
    ORAL_K,
    classify_oral_standing,
    cohort_tier_summary,
    eligible as oral_eligible,
    format_basket_mix,
    oral_references,
    ordinal,
    recency_adjusted_score,
    search_oral_peers,
)
from p_accept.presets import (
    download_preset_peers,
    is_valid_pdf,
    list_presets,
    min_pages_for_venue,
    normalize_venue_name,
    read_peer_provenance,
    search_preset_peers,
)
from p_accept.ranking import (
    DIMENSIONS,
    DIMENSIONS_V2,
    DirectPairwiseResult,
    aggregate_pairwise_results,
    aggregate_rank_results,
    run_comparative_ranking,
    run_direct_pairwise_verification,
)
from p_accept.protocol import (
    MIN_PEER_PAGES,
    STANDARD_MIN_K,
    audit_reference_pool,
    build_protocol_receipt,
    format_protocol_block_error,
    validate_protocol_args,
)
from p_accept.report import format_report_markdown

DEFAULT_VENUES_YAML = Path(__file__).resolve().parents[2] / "configs" / "venues.yaml"
DEFAULT_WEIGHTS_V1_JSON = Path(__file__).resolve().parents[2] / "configs" / "calibration_weights_codex_gpt-6.2-sol.json"
DEFAULT_WEIGHTS_V2_JSON = Path(__file__).resolve().parents[2] / "configs" / "calibration_weights_v2_codex_gpt-6.2-sol.json"
DEFAULT_WEIGHTS_PW_JSON = Path(__file__).resolve().parents[2] / "configs" / "calibration_weights_v25_pairwise_sol.json"
DEFAULT_WEIGHTS_JSON = DEFAULT_WEIGHTS_V2_JSON if DEFAULT_WEIGHTS_V2_JSON.exists() else DEFAULT_WEIGHTS_V1_JSON


def lookup_venue_params(
    venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML
) -> tuple[float, float | None, float | None]:
    """Resolve (accept_rate pi_v, noise_ratio_v, n_reviewers) from configs/venues.yaml."""
    if not venues_yaml.exists():
        return (0.08 if venue.strip().casefold() == "nature" else 0.25), None, None
    cfg = yaml.safe_load(venues_yaml.read_text(encoding="utf-8")) or {}
    venues = cfg.get("venues") or {}
    key_map = {k.lower(): k for k in venues}
    canon = key_map.get(venue.strip().lower())
    if not canon:
        return 0.25, None, None
    vinfo = venues[canon]
    pi_v = float(vinfo.get("default_accept_rate", 0.25))
    noise_v = float(vinfo["noise_ratio_v"]) if "noise_ratio_v" in vinfo else None
    n_rev = float(vinfo["n_reviewers"]) if "n_reviewers" in vinfo else None
    if year is not None and isinstance(vinfo.get("by_year"), dict):
        yinfo = vinfo["by_year"].get(year) or vinfo["by_year"].get(str(year))
        if isinstance(yinfo, dict):
            if "accept_rate" in yinfo:
                pi_v = float(yinfo["accept_rate"])
            if "noise_ratio_v" in yinfo:
                noise_v = float(yinfo["noise_ratio_v"])
            if "n_reviewers" in yinfo:
                n_rev = float(yinfo["n_reviewers"])
    return pi_v, noise_v, n_rev


def lookup_venue_accept_rate(venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML) -> float:
    """Resolve historical venue acceptance rate pi_v from configs/venues.yaml."""
    return lookup_venue_params(venue, year=year, venues_yaml=venues_yaml)[0]


def _load_candidate(path: Path) -> RawPaper:
    if path.suffix.lower() == ".pdf":
        return blind_pdf_file(path, paper_id=f"CAND_{path.stem}", label="candidate")
    text = path.read_text(encoding="utf-8")
    return RawPaper(
        paper_id=f"CAND_{path.stem}",
        title=path.stem,
        raw_text=text,
        source_path=str(path),
        label="candidate",
    )


def _select_pairwise_anchors(
    ref_ordered_keys: list[str],
    ref_blind_map: dict[str, str],
    n_anchors: int = 3,
) -> list[tuple[str, str]]:
    """Select stratified accepted anchor peers (#2, #5, #8 for K=10) for head-to-head verification."""
    keys = [k for k in ref_ordered_keys if k in ref_blind_map]
    if not keys:
        keys = list(ref_blind_map.keys())
    n = len(keys)
    if n <= n_anchors:
        return [(k, ref_blind_map[k]) for k in keys]
    quantiles = (0.15, 0.45, 0.78) if n_anchors == 3 else np.linspace(0.15, 0.85, n_anchors)
    picked: list[str] = []
    for q in quantiles:
        idx = int(min(n - 1, max(0, round(float(q) * (n - 1)))))
        if keys[idx] not in picked:
            picked.append(keys[idx])
    for k in keys:
        if len(picked) >= n_anchors:
            break
        if k not in picked:
            picked.append(k)
    return [(k, ref_blind_map[k]) for k in picked[:n_anchors]]


def cmd_presets(args: argparse.Namespace) -> int:
    entries = list_presets()
    if args.venue:
        venue = normalize_venue_name(args.venue).casefold()
        entries = [entry for entry in entries if entry["venue"].casefold() == venue]
    if args.json:
        print(json.dumps(entries, ensure_ascii=False, indent=2))
    else:
        print(f"{'Venue':<10} {'Year':>4}  {'Domain':<28} {'Papers':>7} {'Direct PDFs':>11}")
        for entry in entries:
            print(
                f"{entry['venue']:<10} {entry['year']:>4}  {entry['domain']:<28} "
                f"{entry['count']:>7} {entry['direct_pdf_count']:>11}"
            )
    return 0


def cmd_search_peers(args: argparse.Namespace) -> int:
    path = Path(args.candidate)
    candidate = _load_candidate(path)
    title = candidate.title
    query_text = candidate.abstract or candidate.raw_text
    if path.suffix.lower() == ".pdf" and not candidate.abstract:
        abstract, _, _ = _strip_preamble_keep_from_abstract(candidate.raw_text, title=title)
        query_text = abstract or candidate.raw_text
    elif path.suffix.lower() in {".txt", ".md"}:
        title = next(
            (line.strip().lstrip("# ").strip()
             for line in candidate.raw_text.splitlines() if line.strip()),
            "",
        )
    if getattr(args, "oral_only", False):
        preset, matches, _ = search_oral_peers(
            candidate,
            args.venue,
            target_year=args.year,
            ref_year=args.ref_year,
            top_k=args.top,
            allow_spotlight_fallback=False,
            min_required=1,
        )
    else:
        preset, matches = search_preset_peers(
            query_text, args.venue, target_year=args.year, ref_year=args.ref_year,
            top_k=args.top, candidate_title=title,
        )
    paths = []
    if preset is not None and matches and args.download_dir is not None:
        result = download_preset_peers(preset, matches, k=args.k, cache_dir=args.download_dir)
        paths = result["pdf_paths"]

    if args.json:
        print(json.dumps({
            "preset": preset, "matches": matches, "pdf_paths": [str(pdf) for pdf in paths],
        }, ensure_ascii=False, indent=2))
    elif preset is None:
        print(f"No preset catalog found for {args.venue}.")
    elif not matches and getattr(args, "oral_only", False):
        print(f"No tagged oral or award peers found for {args.venue} {preset['year']}.")
    else:
        print(f"{preset['venue']} {preset['year']} accepted peers")
        print(f"{'Rank':>4} {'Similarity':>10}  {'Tier':<10}  Title / PDF or DOI")
        for rank, paper in enumerate(matches, start=1):
            link = paper.get("pdf_url") or paper.get("doi") or ""
            print(f"{rank:>4} {paper['similarity']:>10.4f}  {paper.get('tier', ''):<10}  {paper['title']}")
            if link:
                print(f"                             {link}")
        if args.download_dir is not None:
            print(f"Downloaded or reused {len(paths)} PDF(s)")
            for pdf in paths:
                print(pdf)
    return 0


def cmd_fetch_refs(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if args.source == "auto":
        saved = fetch_venue_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Auto-fetched {len(saved)} verified {args.venue} {args.year} PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "openalex":
        saved = fetch_openalex_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Downloaded {len(saved)} OpenAlex PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "arxiv":
        saved = fetch_arxiv_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Downloaded {len(saved)} arXiv PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "local":
        src = Path(args.local_dir)
        pdfs = sorted(src.glob("*.pdf"))[: args.count]
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in pdfs:
            dest = out_dir / p.name
            if not dest.exists():
                dest.symlink_to(p.resolve())
        print(f"Linked {len(pdfs)} local PDFs into {out_dir}")
        return 0
    print(f"Unsupported source: {args.source}", file=sys.stderr)
    return 1


def cmd_blind(args: argparse.Namespace) -> int:
    cand = _load_candidate(Path(args.candidate))
    refs = load_local_pdf_dir(Path(args.refs_dir), venue=args.venue or "", limit=args.k)
    if not refs:
        print(f"No PDF reference papers found in {args.refs_dir}", file=sys.stderr)
        return 1

    pool = create_sealed_pool(
        cand,
        refs,
        max_body_chars=args.max_chars,
        include_title=False,
        strict=True,
    )
    arena, manifest = pool.save(args.out_dir, args.sealed_dir)
    print(f"Blinded & shuffled {len(pool.papers)} papers (ALL passed automated leakage audit).")
    print(f"  Blind arena (safe for offline evaluator): {arena}")
    print(f"  Sealed key map (DO NOT pass to evaluator): {manifest}")
    return 0


def _run_single_model_stages(
    model_spec: str,
    cand: RawPaper,
    cand_blind_text: str,
    cand_imgs: list[str] | None,
    refs: list[RawPaper],
    ref_blind_texts: list[str],
    ref_imgs_list: list[list[str] | None],
    *,
    prompt_ver: str,
    permutations: int,
    seed: int,
    workers: int,
    ckpt: CheckpointStore | None,
    independent_dims: bool = True,
    evaluator: BaseOfflineEvaluator | None = None,
) -> tuple[TechnicalDossier, Any]:
    """Run parallel Stage A dossiers and Stage B blind multi-permutation ranking for one evaluator."""
    ev = evaluator if evaluator is not None else create_evaluator(model_spec)
    ev_vision = bool(getattr(ev, "supports_vision", True))
    all_jobs: list[tuple[str, str, list[str] | None]] = [
        (cand.paper_id, cand_blind_text, cand_imgs if ev_vision else None)
    ]
    for r, r_txt, r_imgs in zip(refs, ref_blind_texts, ref_imgs_list):
        all_jobs.append((r.paper_id, r_txt, r_imgs if ev_vision else None))

    dossiers_by_id: dict[str, TechnicalDossier] = {}
    if workers <= 1:
        for pid, txt, imgs in all_jobs:
            dossiers_by_id[pid] = extract_dossier(
                pid, txt, ev, checkpoint=ckpt, prompt_version=prompt_ver, image_paths=imgs
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    extract_dossier,
                    pid,
                    txt,
                    ev,
                    checkpoint=ckpt,
                    prompt_version=prompt_ver,
                    image_paths=imgs,
                ): pid
                for pid, txt, imgs in all_jobs
            }
            for fut in as_completed(futs):
                pid = futs[fut]
                dossiers_by_id[pid] = fut.result()

    cand_dossier = dossiers_by_id[cand.paper_id]
    ref_dossiers = [dossiers_by_id[r.paper_id] for r in refs]
    rank_res = run_comparative_ranking(
        cand_dossier,
        ref_dossiers,
        ev,
        n_permutations=permutations,
        seed=seed,
        checkpoint=ckpt,
        prompt_version=prompt_ver,
        workers=workers,
        independent_dims=independent_dims,
    )
    return cand_dossier, rank_res


def _run_blind_cohort_pipeline(
    *,
    cand: RawPaper,
    cand_path: Path,
    refs: list[RawPaper],
    venue: str,
    models_to_run: list[str],
    primary_model: str,
    use_v2: bool,
    prompt_ver: str,
    max_chars: int,
    use_vision: bool,
    use_indep: bool,
    use_pairwise: bool,
    use_bidir: bool,
    permutations: int,
    seed: int,
    workers: int,
    ckpt: CheckpointStore | None,
    stage_prefix: str = "",
    strict_pairwise: bool = False,
) -> tuple[TechnicalDossier, Any, list[tuple[str, TechnicalDossier, Any]], DirectPairwiseResult | None]:
    """Run blind Stage A + Stage B + Stage C over (candidate + K reference peers)."""
    import secrets as _secrets

    all_raw_items: list[tuple[bool, RawPaper, Path | None]] = [(True, cand, cand_path)]
    for r in refs:
        all_raw_items.append((False, r, Path(r.source_path) if r.source_path else None))
    _rng_blind = _secrets.SystemRandom()
    _rng_blind.shuffle(all_raw_items)

    evaluators_by_spec: dict[str, BaseOfflineEvaluator] = {}
    for m_spec in models_to_run:
        if m_spec not in evaluators_by_spec:
            evaluators_by_spec[m_spec] = create_evaluator(m_spec)

    want_vision = use_vision and cand_path.suffix.lower() == ".pdf"
    eff_vision = want_vision and any(
        getattr(ev, "supports_vision", True) for ev in evaluators_by_spec.values()
    )
    if want_vision and not eff_vision:
        print(
            f"{stage_prefix}[0.5/4] Vision disabled automatically: selected evaluator(s) do not support image inputs."
        )
    eff_max_chars, eff_max_montages = compute_equalized_cohort_budget(
        refs, max_body_chars=max_chars, max_montages=3
    )
    if eff_max_chars < max_chars or eff_max_montages < 3:
        print(
            f"{stage_prefix}[0.5/4] Equalized cohort budget to {eff_max_chars:,} chars & {eff_max_montages} montage(s) "
            f"to match {venue} reference page format."
        )

    blind_by_pid: dict[str, str] = {}
    slot_by_pid: dict[str, int] = {}
    for slot_idx, (_, raw_p, _) in enumerate(all_raw_items, start=1):
        bp = blind_paper(raw_p, f"Paper_{slot_idx:02d}", max_body_chars=eff_max_chars, include_title=False, strict=True)
        blind_by_pid[raw_p.paper_id] = bp.blind_text
        slot_by_pid[raw_p.paper_id] = slot_idx

    cand_blind_text = blind_by_pid[cand.paper_id]
    ref_blind_texts = [blind_by_pid[r.paper_id] for r in refs]
    ref_blind_map = {r.paper_id: blind_by_pid[r.paper_id] for r in refs}

    print(
        f"{stage_prefix}[1/4] Extracting blind Stage A technical dossiers ({1 + len(refs)} papers, "
        f"pipeline={'v2.5' if use_pairwise else ('v2' if use_v2 else 'v1')}, vision={eff_vision}, workers={workers})..."
    )
    with tempfile.TemporaryDirectory(prefix="p_accept_montages_") as mdir:
        imgs_by_pid: dict[str, list[str] | None] = {}
        for _, raw_p, src_p in all_raw_items:
            slot_idx = slot_by_pid[raw_p.paper_id]
            if eff_vision and src_p is not None and src_p.suffix.lower() == ".pdf" and src_p.exists():
                m_paths = render_blind_page_montages(
                    src_p, Path(mdir) / f"doc_{slot_idx:02d}", max_montages=eff_max_montages
                )
                imgs_by_pid[raw_p.paper_id] = [str(mp) for mp in m_paths]
            else:
                imgs_by_pid[raw_p.paper_id] = None

        cand_imgs = imgs_by_pid[cand.paper_id]
        ref_imgs_list = [imgs_by_pid[r.paper_id] for r in refs]

        dim_mode = "KV-cached independent aspect forks" if use_indep else "joint 6-dim"
        print(
            f"{stage_prefix}[2/4] Running Stage B blind multi-permutation ranking "
            f"(K={len(refs)}, M={permutations}, {dim_mode}, workers={workers})..."
        )
        per_model_results: list[tuple[str, TechnicalDossier, Any]] = []
        for m_spec in models_to_run:
            c_dos, r_res = _run_single_model_stages(
                m_spec,
                cand,
                cand_blind_text,
                cand_imgs,
                refs,
                ref_blind_texts,
                ref_imgs_list,
                prompt_ver=prompt_ver,
                permutations=permutations,
                seed=seed,
                workers=workers,
                ckpt=ckpt,
                independent_dims=use_indep,
                evaluator=evaluators_by_spec[m_spec],
            )
            per_model_results.append((m_spec, c_dos, r_res))

    primary_dossier = per_model_results[0][1]
    ensemble_rank = aggregate_rank_results([r for _, _, r in per_model_results])

    pairwise_res: DirectPairwiseResult | None = None
    if use_pairwise:
        anchors = _select_pairwise_anchors(ensemble_rank.ref_ordered_keys, ref_blind_map, n_anchors=3)
        duel_mode = "bidirectional A/B+B/A" if use_bidir else "single-order"
        print(
            f"{stage_prefix}[3/4] Running Stage C parallel direct Advocate+Skeptic pairwise verification "
            f"({len(anchors)} anchors, {duel_mode}, models={len(models_to_run)}, workers={workers})..."
        )
        pw_results: list[DirectPairwiseResult] = []
        for m_spec in models_to_run:
            pw_results.append(
                run_direct_pairwise_verification(
                    cand.paper_id,
                    cand_blind_text,
                    anchors,
                    evaluators_by_spec[m_spec],
                    seed=seed,
                    checkpoint=ckpt,
                    bidirectional=use_bidir,
                    workers=workers,
                    strict=strict_pairwise,
                )
            )
        pairwise_res = aggregate_pairwise_results(pw_results)
    else:
        print(f"{stage_prefix}[3/4] Skipping Stage C direct pairwise verification (--no-pairwise or v1 pipeline).")

    return primary_dossier, ensemble_rank, per_model_results, pairwise_res


def _run_stage2_oral_cohort(
    *,
    args: argparse.Namespace,
    cand: RawPaper,
    cand_path: Path,
    stage1_refs: list[RawPaper],
    refs_dir: Path,
    prior_yr: int,
    cal_pred: dict[str, Any],
    models_to_run: list[str],
    use_v2: bool,
    prompt_ver: str,
    max_chars: int,
    use_vision: bool,
    use_indep: bool,
    use_pairwise: bool,
    use_bidir: bool,
    workers: int,
    ckpt: CheckpointStore | None,
    recency_offset: float = 0.0,
) -> dict[str, Any]:
    """Run parallel Stage-2 top-tier cohort standing when Stage 1 reaches Accept or Strong Accept.

    Reuses the exact Stage-1 blind cohort methodology against K disjoint Oral / Award (or Spotlight
    fallback) peers. Does NOT recalibrate or modify Stage 1's P(Accept) or Positioning Verdict.
    """
    pos = cal_pred.get("positioning") or {}
    if not oral_eligible(pos):
        return {"status": "below_threshold"}
    if getattr(args, "no_oral", False):
        return {"status": "disabled"}

    oral_k = max(3, int(getattr(args, "oral_k", ORAL_K) or ORAL_K))
    award_quota = max(0, int(getattr(args, "oral_awards", AWARD_QUOTA) if getattr(args, "oral_awards", None) is not None else AWARD_QUOTA))
    explicit = getattr(args, "oral_refs_dir", None)
    oral_dir = Path(explicit) if explicit else refs_dir / "oral"
    fetch = not (explicit or getattr(args, "refs_dir", None))

    p_pct = float(cal_pred.get("p_accept", 0.0)) * 100.0
    tier_label = str(pos.get("label") or "Accept")
    print(
        f"\n[Stage 2] Your paper has a strong chance of acceptance ({tier_label}, P(Accept) = {p_pct:.1f}%).\n"
        f"          Taking a little extra time to assess its standing among accepted papers by benchmarking\n"
        f"          it in parallel against {oral_k} disjoint top-tier {args.venue} {prior_yr} peers "
        f"(targeting up to {award_quota} Best/Award + {max(0, oral_k - award_quota)} Oral/Spotlight)..."
    )
    try:
        pool, cohort_tier = oral_references(
            cand,
            stage1_refs,
            args.venue,
            prior_yr,
            directory=oral_dir,
            fetch=fetch,
            k=oral_k,
            award_quota=award_quota,
            allow_spotlight_fallback=True,
        )
        if len(pool.valid_refs) < oral_k or pool.low_relevance:
            print(
                f"[Stage 2] Only {len(pool.valid_refs)}/{oral_k} relevant disjoint top-tier peers available "
                f"for {args.venue} {prior_yr}; keeping Stage 1 report without Stage 2 standing.",
                file=sys.stderr,
            )
            return {
                "status": "unavailable",
                "n_valid": len(pool.valid_refs),
                "required_k": oral_k,
                "issues": pool.issues,
            }

        oral_refs = pool.valid_refs[:oral_k]
        oral_audits = pool.peer_audits[:oral_k]
        tier_counts: dict[str, int] = {}
        for r in oral_refs:
            t = str(r.label or "oral").lower()
            tier_counts[t] = tier_counts.get(t, 0) + 1
        cohort_tier, label_en, label_zh = cohort_tier_summary([r.label for r in oral_refs])
        mix_en = format_basket_mix(tier_counts, zh=False)
        mix_zh = format_basket_mix(tier_counts, zh=True)
        _, oral_rank, oral_per_model, oral_pw = _run_blind_cohort_pipeline(
            cand=cand,
            cand_path=cand_path,
            refs=oral_refs,
            venue=f"{args.venue} {label_en}",
            models_to_run=models_to_run,
            primary_model=args.model,
            use_v2=use_v2,
            prompt_ver=prompt_ver,
            max_chars=max_chars,
            use_vision=use_vision,
            use_indep=use_indep,
            use_pairwise=use_pairwise,
            use_bidir=use_bidir,
            permutations=int(args.permutations),
            seed=int(args.seed) + 1000,
            workers=workers,
            ckpt=ckpt,
            stage_prefix="[Stage 2] ",
            strict_pairwise=True,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"[Stage 2] Top-tier cohort assessment failed ({type(exc).__name__}: {exc}). "
            "Keeping Stage 1 report unchanged.",
            file=sys.stderr,
        )
        return {"status": "failed", "error_type": type(exc).__name__}

    overall_pct = float(oral_rank.dim_percentiles.get("overall", 0.5))
    accepted_score = recency_adjusted_score(overall_pct, recency_offset)
    overall_rank = float(oral_rank.dim_mean_ranks.get("overall", (len(oral_refs) + 2) / 2))
    standing = classify_oral_standing(accepted_score, cohort_tier)
    ref_ranks = getattr(oral_rank, "ref_mean_ranks_overall", None) or {}
    award_ids = [r.paper_id for r in oral_refs if str(r.label or "").lower() == "award"]
    awards_beaten = sum(1 for pid in award_ids if pid in ref_ranks and overall_rank < float(ref_ranks[pid]))
    awards_tied = sum(1 for pid in award_ids if pid in ref_ranks and abs(overall_rank - float(ref_ranks[pid])) < 1e-6)
    award_standing = {
        "n_awards": len(award_ids),
        "beaten": awards_beaten,
        "tied": awards_tied,
    }
    aw_note = f" · outranked {awards_beaten}/{len(award_ids)} Best/Award" if award_ids else ""
    rec_note = (
        f" · raw {overall_pct * 100:.0f}%, prior-yr adj {recency_offset:+.2f}"
        if abs(recency_offset) > 1e-6
        else ""
    )
    print(
        f"[Stage 2] Complete: #{overall_rank:.1f}/{len(oral_refs) + 1} "
        f"(Accepted Score {accepted_score * 100:.0f}% among {mix_en}{aw_note}{rec_note})."
    )
    return {
        "status": "scored",
        "methodology": "stage1_cohort_reuse",
        "cohort_tier": cohort_tier,
        "cohort_label": label_en,
        "cohort_label_zh": label_zh,
        "tier_counts": tier_counts,
        "basket_mix": mix_en,
        "basket_mix_zh": mix_zh,
        "award_standing": award_standing,
        "k_refs": len(oral_refs),
        "ref_year": prior_yr,
        "source": "preset" if fetch else "local_manifest",
        "mean_topic_similarity": pool.mean_topic_similarity,
        "overall_percentile": round(overall_pct, 4),
        "accepted_score": round(accepted_score, 4),
        "recency_logit_offset": round(float(recency_offset), 4),
        "overall_mean_rank": round(overall_rank, 3),
        "standing": standing,
        "ranking": oral_rank.to_dict(),
        **({"ensemble_rankings": [r.to_dict() for _, _, r in oral_per_model]} if len(oral_per_model) > 1 else {}),
        "pairwise": oral_pw.to_dict() if oral_pw is not None else None,
        "references": [
            {
                **p.to_dict(),
                "tier": r.label,
                **({"award_name": r.metadata["award_name"]} if r.metadata.get("award_name") else {}),
                **({"blind_mean_rank": float(ref_ranks[r.paper_id])} if r.paper_id in ref_ranks else {}),
            }
            for p, r in zip(oral_audits, oral_refs)
        ],
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    override_reason = (getattr(args, "allow_nonstandard_protocol", None) or "").strip()
    arg_deviations = validate_protocol_args(args)
    if arg_deviations and not override_reason:
        print(
            format_protocol_block_error(
                title="Non-standard P-Accept evaluation flags detected.",
                violations=arg_deviations,
                next_steps=[
                    "Run with the Standard Protocol defaults (K>=10, M>=3, topic_matched, vision ON, independent aspect forks ON, bidirectional pairwise ON).",
                    'Or, ONLY after explicit user approval, re-run with: --allow-nonstandard-protocol "<user-approved reason>"',
                ],
            ),
            file=sys.stderr,
        )
        return 2

    use_v2 = getattr(args, "pipeline", "v2") == "v2"
    prompt_ver = "v3_full_veto" if use_v2 else "v2_forensic"
    max_chars = args.max_chars if args.max_chars is not None else (70000 if use_v2 else 16000)
    use_vision = use_v2 and not getattr(args, "no_vision", False)
    use_pairwise = use_v2 and not getattr(args, "no_pairwise", False)
    workers = max(1, int(getattr(args, "workers", 6)))

    cand_path = Path(args.candidate)
    cand = _load_candidate(cand_path)
    cand_query_text = f"{cand.title}\n{cand.abstract or cand.raw_text[:2500]}".strip()
    ref_selection = getattr(args, "ref_selection", "topic_matched")
    prior_yr = int(getattr(args, "ref_year", None) or ((args.year - 1) if args.year else 2025))
    required_k = max(STANDARD_MIN_K, int(args.k)) if not override_reason else max(3, int(args.k))

    auto_fetched = False
    if args.refs_dir:
        refs_dir = Path(args.refs_dir)
    else:
        auto_fetched = True
        safe_v = "".join(ch if ch.isalnum() else "_" for ch in args.venue.strip()) or "venue"
        refs_dir = Path(f"./refs_{safe_v}_{prior_yr}")
        eff_topic = (getattr(args, "ref_topic", "") or "").strip()
        if not eff_topic and ref_selection == "topic_matched":
            eff_topic = extract_candidate_topic_query(cand, max_terms=5)
        min_pages = min_pages_for_venue(args.venue)
        source_id = _pinned_source(args.venue)
        cached = read_peer_provenance(refs_dir)
        existing = [
            path for path in refs_dir.glob("*.pdf")
            if (not source_id or (
                cached.get(path.name, {}).get("openalex_source_id") == source_id
                and cached[path.name].get("year") == prior_yr
            )) and is_valid_pdf(path.read_bytes(), min_pages)
        ]
        if len(existing) < required_k:
            print(
                f"[0/4] Auto-fetching {required_k} same-field prior-year accepted {args.venue} ({prior_yr}) papers "
                f"(subfield: {eff_topic or 'venue-wide'}) via presets, OpenAlex, or arXiv into {refs_dir}..."
            )
            fetch_venue_references(
                venue=args.venue,
                year=prior_yr,
                out_dir=refs_dir,
                count=required_k,
                topic=eff_topic,
                candidate_text=(cand.abstract or cand.raw_text) if ref_selection == "topic_matched" else "",
                candidate_title=cand.title,
                seed=args.seed,
            )

    peer_provenance = read_peer_provenance(refs_dir)
    # Load a small buffer when the local folder has >K papers so rejected duplicates/short PDFs don't underfill K
    raw_refs = load_local_pdf_dir(
        refs_dir,
        venue=args.venue,
        year=prior_yr if auto_fetched else None,
        limit=max(required_k + 5, int(args.k) + 5),
        candidate_text=cand_query_text if ref_selection == "topic_matched" else "",
        strategy=ref_selection,
        seed=args.seed,
        prefer_verified=auto_fetched,
    )
    pool_audit = audit_reference_pool(
        cand,
        raw_refs,
        required_k=required_k,
        ref_selection=ref_selection,
        min_pages=min_pages_for_venue(args.venue) if auto_fetched else MIN_PEER_PAGES,
        peer_provenance=peer_provenance,
    )
    # Trim audited pool down to exact target K (preserving top topic-matched order)
    target_k = int(args.k)
    if len(pool_audit.valid_refs) > target_k:
        pool_audit.valid_refs = pool_audit.valid_refs[:target_k]
        pool_audit.peer_audits = pool_audit.peer_audits[:target_k]
        sims_trimmed = [p.topic_similarity for p in pool_audit.peer_audits]
        pool_audit.mean_topic_similarity = round(float(np.mean(sims_trimmed)), 4) if sims_trimmed else 0.0
        pool_audit.min_topic_similarity = round(float(np.min(sims_trimmed)), 4) if sims_trimmed else 0.0
    refs = pool_audit.valid_refs

    pool_blocked = (len(refs) < required_k) or (pool_audit.low_relevance and not override_reason)
    if pool_blocked:
        eff_topic = (getattr(args, "ref_topic", "") or "").strip() or extract_candidate_topic_query(cand, max_terms=5)
        suggestions = suggest_same_field_papers(
            args.venue,
            prior_yr,
            topic=eff_topic,
            candidate_text=cand.abstract or cand.raw_text,
            candidate_title=cand.title,
            limit=max(required_k, 10),
        )
        violations = list(pool_audit.issues) or [
            f"Only {len(refs)}/{required_k} valid same-field prior-year accepted peers available for {args.venue} {prior_yr}."
        ]
        next_steps = [
            f"Download at least {required_k} same-field accepted {args.venue} {prior_yr} PDFs into {refs_dir} and re-run with --refs-dir {refs_dir}.",
            'Or, ONLY if the user explicitly approves a smaller or non-same-field reference pool, re-run with --allow-nonstandard-protocol "<user-approved reason>".',
        ]
        print(
            format_protocol_block_error(
                title=f"Reference pool audit failed for {args.venue} {prior_yr} (subfield: '{eff_topic}').",
                violations=violations,
                next_steps=next_steps,
            ),
            file=sys.stderr,
        )
        if suggestions:
            refs_dir.mkdir(parents=True, exist_ok=True)
            sug_md = [f"# Suggested {args.venue} {prior_yr} Same-Field Papers to Download\n"]
            print(f"\nClosest same-field {args.venue} {prior_yr} accepted papers:", file=sys.stderr)
            for idx_s, s in enumerate(suggestions, start=1):
                line = f"  {idx_s}. {s['title']} — {s['url']}"
                print(line, file=sys.stderr)
                sug_md.append(f"{idx_s}. **{s['title']}** — {s['url']}")
            sug_file = refs_dir / "SUGGESTED_PAPERS_TO_DOWNLOAD.md"
            sug_file.write_text("\n".join(sug_md) + "\n", encoding="utf-8")
            print(f"\nSaved download list to: {sug_file}", file=sys.stderr)
        return 2

    if getattr(args, "no_cache", False):
        ckpt = None
    elif args.checkpoint:
        ckpt = CheckpointStore(args.checkpoint)
    else:
        ckpt = CheckpointStore(Path.home() / ".cache" / "p-accept" / "eval_cache.jsonl")

    models_to_run = [args.model]
    if getattr(args, "ensemble_model", None):
        models_to_run.append(args.ensemble_model)

    use_indep = not getattr(args, "joint_dims", False)
    use_bidir = not getattr(args, "no_swap_pairwise", False)
    primary_dossier, primary_rank, per_model_results, pairwise_res = _run_blind_cohort_pipeline(
        cand=cand,
        cand_path=cand_path,
        refs=refs,
        venue=args.venue,
        models_to_run=models_to_run,
        primary_model=args.model,
        use_v2=use_v2,
        prompt_ver=prompt_ver,
        max_chars=max_chars,
        use_vision=use_vision,
        use_indep=use_indep,
        use_pairwise=use_pairwise,
        use_bidir=use_bidir,
        permutations=args.permutations,
        seed=args.seed,
        workers=workers,
        ckpt=ckpt,
        stage_prefix="",
        strict_pairwise=False,
    )

    print("[4/4] Applying OpenReview-calibrated Bayesian prior-odds & venue-noise model...")
    default_w = DEFAULT_WEIGHTS_V2_JSON if (use_v2 and DEFAULT_WEIGHTS_V2_JSON.exists()) else DEFAULT_WEIGHTS_V1_JSON
    weights_path = Path(args.weights) if args.weights else default_w
    if not weights_path.exists():
        print(f"Calibration weights not found at {weights_path}. Run calibration first.", file=sys.stderr)
        return 1
    cal = PriorAdjustedCalibrator.load(weights_path)

    yaml_pi, noise_v, n_rev = lookup_venue_params(args.venue, year=args.year)
    pi_v = float(args.accept_rate) if args.accept_rate is not None else yaml_pi
    if getattr(args, "no_noise_scaling", False):
        noise_v, n_rev = None, None

    # Average peer-anchored features across ensemble models if --ensemble-model was provided
    def _extract_feat(rk: Any) -> dict[str, float]:
        return rk.feature_dict_v2() if "r_veto_resistance" in cal.feature_names else rk.feature_dict()

    if len(per_model_results) == 1:
        feat_dict = _extract_feat(primary_rank)
        perm_std = primary_rank.perm_std_overall
    else:
        fdicts = [_extract_feat(r) for _, _, r in per_model_results]
        feat_dict = {k: float(np.mean([fd[k] for fd in fdicts])) for k in fdicts[0]}
        perm_std = float(np.mean([r.perm_std_overall for _, _, r in per_model_results]))

    # Apply forward-year recency-drift correction when comparing against prior-year peers
    # (0.0 automatically if user explicitly passes --ref-year == --year).
    raw_rec_off = getattr(args, "recency_offset", None)
    if raw_rec_off is not None:
        recency_offset = float(raw_rec_off)
    elif args.year is not None and getattr(args, "ref_year", None) is not None and int(args.ref_year) >= int(args.year):
        recency_offset = 0.0
    else:
        recency_offset = DEFAULT_FORWARD_YEAR_RECENCY_OFFSET

    pw_weights_path = Path(args.pairwise_weights) if getattr(args, "pairwise_weights", None) else DEFAULT_WEIGHTS_PW_JSON
    if pairwise_res is not None and pw_weights_path.exists():
        cal_pw = PriorAdjustedCalibrator.load(pw_weights_path)
        cal_pred = predict_fused_with_ci(
            cal,
            cal_pw,
            feat_dict,
            {"pw_win_rate": pairwise_res.pw_win_rate, "pw_margin_mean": pairwise_res.pw_margin_mean},
            venue_accept_rate=pi_v,
            alpha_pw=float(getattr(args, "pairwise_alpha", 0.35)),
            venue_noise_ratio=noise_v,
            venue_n_reviewers=n_rev,
            recency_logit_offset=recency_offset,
            k_refs=len(refs),
            perm_std_overall=perm_std,
            seed=args.seed,
        )
    else:
        cal_pred = cal.predict_with_ci(
            feat_dict,
            venue_accept_rate=pi_v,
            venue_noise_ratio=noise_v,
            venue_n_reviewers=n_rev,
            recency_logit_offset=recency_offset,
            k_refs=len(refs),
            perm_std_overall=perm_std,
            seed=args.seed,
        )

    # Apply Stage A forensic veto consistency guard (aggregated across ensemble when present)
    eff_v = cal.train_noise_ratio if noise_v is None else float(noise_v)
    eff_m = cal.train_n_reviewers if n_rev is None else float(n_rev)
    agg_flaw, agg_champ = aggregate_stage_a_veto_and_champion([d for _, d, _ in per_model_results])
    cal_pred["positioning"] = classify_positioning(
        cal_pred["p_accept"],
        pi_v,
        fatal_flaw_severity=agg_flaw,
        champion_strength=agg_champ,
        p_single_shot=cal_pred.get("p_single_shot"),
        venue_noise_ratio=eff_v,
        venue_n_reviewers=eff_m,
        ai_noise_var=cal.ai_noise_var,
    )

    actual_vision_used = bool(
        use_vision
        and cand_path.suffix.lower() == ".pdf"
        and any(getattr(d, "vision_used", False) for _, d, _ in per_model_results)
    )
    protocol_receipt = build_protocol_receipt(
        deviations=arg_deviations,
        override_reason=override_reason or None,
        k_refs=len(refs),
        permutations=int(args.permutations),
        pipeline="v2.5" if pairwise_res is not None else ("v2" if use_v2 else "v1"),
        ref_selection=ref_selection,
        ref_source="auto_openalex_arxiv" if auto_fetched else f"local:{refs_dir.name}",
        ref_year=prior_yr,
        vision=actual_vision_used,
        independent_dims=use_indep,
        pairwise=pairwise_res is not None,
        bidirectional_pairwise=bool(pairwise_res is not None and not getattr(args, "no_swap_pairwise", False)),
        noise_scaling=not getattr(args, "no_noise_scaling", False),
        blinding_audit_passed=True,
        pool_audit=pool_audit,
    )

    oral_comparison = _run_stage2_oral_cohort(
        args=args,
        cand=cand,
        cand_path=cand_path,
        stage1_refs=refs,
        refs_dir=refs_dir,
        prior_yr=prior_yr,
        cal_pred=cal_pred,
        models_to_run=models_to_run,
        use_v2=use_v2,
        prompt_ver=prompt_ver,
        max_chars=max_chars,
        use_vision=use_vision,
        use_indep=use_indep,
        use_pairwise=use_pairwise,
        use_bidir=use_bidir,
        workers=workers,
        ckpt=ckpt,
        recency_offset=recency_offset,
    )
    cal_pred["positioning"] = apply_stage2_strong_accept_gate(
        cal_pred["positioning"], oral_comparison
    )

    display_title = cand.title.strip() if (cand.title and cand.title.strip()) else cand_path.name
    report_md = format_report_markdown(
        display_title,
        args.venue,
        primary_rank,
        cal_pred,
        primary_dossier.dossier,
        pairwise_res=pairwise_res,
        ensemble_models=[r.model for _, _, r in per_model_results] if len(per_model_results) > 1 else None,
        venue_noise_info=(noise_v, n_rev),
        protocol_audit=protocol_receipt,
        oral_comparison=oral_comparison,
    )
    out_raw = Path(args.out) if args.out else Path(f"./{cand_path.stem}_p_accept_report.pdf")
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    md_out = out_raw.with_suffix(".md") if out_raw.suffix.lower() in {".pdf", ".json"} else out_raw
    json_out = md_out.with_suffix(".json")
    pdf_out = out_raw if out_raw.suffix.lower() == ".pdf" else md_out.with_suffix(".pdf")

    md_out.write_text(report_md, encoding="utf-8")
    payload: dict[str, Any] = {
        "candidate": str(cand_path),
        "candidate_title": display_title,
        "venue": args.venue,
        "year": args.year,
        "ref_year": prior_yr,
        "pipeline": "v2.5" if pairwise_res is not None else ("v2" if use_v2 else "v1"),
        "venue_noise_info": {"noise_ratio_v": noise_v, "n_reviewers": n_rev},
        "protocol_audit": protocol_receipt,
        "reference_pool": protocol_receipt["references"],
        "calibration": cal_pred,
        "ranking": primary_rank.to_dict(),
        "dossier": primary_dossier.dossier,
        "oral_comparison": oral_comparison,
    }
    if pairwise_res is not None:
        payload["pairwise"] = pairwise_res.to_dict()
    if len(per_model_results) > 1:
        payload["ensemble_rankings"] = [r.to_dict() for _, _, r in per_model_results]
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    saved_msg = f"Saved report to {md_out} and JSON to {json_out}"
    if not getattr(args, "no_pdf", False):
        from p_accept.pdf_report import render_report_pdf

        pdf_lang = str(getattr(args, "lang", "en") or "en")
        engine = render_report_pdf(payload, pdf_out, lang=pdf_lang)
        saved_msg += f" and PDF ({engine}, {pdf_lang}) to {pdf_out}"
    print(saved_msg)
    print("\n" + report_md)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.features_json).read_text(encoding="utf-8"))
    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
    cols = FEATURE_COLUMNS_V2 if getattr(args, "pipeline", "v2") == "v2" else FEATURE_COLUMNS

    def _get(row: dict[str, Any], col: str) -> float:
        if col in row:
            return float(row[col])
        if "features_v2" in row and col in row["features_v2"]:
            return float(row["features_v2"][col])
        raise KeyError(f"Missing feature {col!r} in calibration row")

    X = np.array([[_get(r, c) for c in cols] for r in rows], dtype=float)
    y = np.array([int(r["y_accept"]) for r in rows], dtype=int)
    cal = PriorAdjustedCalibrator.fit(X, y, cols, metadata={"source": args.features_json})
    cal.save(args.out)
    print(f"Fitted PriorAdjustedCalibrator (N={len(y)}, d={len(cols)}, prev={cal.train_prevalence:.3f}, C={cal.c_reg}) -> {args.out}")
    return 0


def cmd_render_pdf(args: argparse.Namespace) -> int:
    from p_accept.pdf_report import render_report_pdf

    in_path = Path(args.input_json)
    if not in_path.exists():
        print(f"Input JSON not found: {in_path}", file=sys.stderr)
        return 1
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    if args.title:
        payload["candidate_title"] = args.title
    out_pdf = Path(args.out) if args.out else in_path.with_suffix(".pdf")
    engine = render_report_pdf(payload, out_pdf, engine=args.engine, lang=args.lang)
    print(f"Rendered editorial PDF ({engine}, {args.lang}) -> {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")
    return 0


def cmd_wizard(args: argparse.Namespace) -> int:
    """Interactive terminal walkthrough for running P-Accept without memorizing flags."""
    print("=== P-Accept Interactive Evaluation Wizard ===\n")
    cand = input("1. Candidate PDF or Markdown path: ").strip()
    if not cand:
        print("Aborted: candidate path is required.", file=sys.stderr)
        return 1
    venue = input("2. Target venue [e.g. ICLR, NeurIPS, ICML, CVPR, ACL, ISCA, ASPLOS] (default: ICLR): ").strip() or "ICLR"
    year_s = input("3. Target year (default: 2026): ").strip() or "2026"
    year = int(year_s) if year_s.isdigit() else None
    ref_choice = input("4. Reference source — [A]uto-fetch from arXiv or [L]ocal PDF folder? (A/l, default: A): ").strip().lower()

    if not ref_choice.startswith("l"):
        prior_yr = (year - 1) if year else 2025
        refs_dir = Path(f"./refs_{venue}_{prior_yr}")
        print(f"Auto-fetching 10 prior-year accepted papers for {venue} {prior_yr} via presets, OpenAlex, or arXiv into {refs_dir}...")
        fetch_venue_references(venue=venue, year=prior_yr, out_dir=refs_dir, count=10)
    else:
        refs_s = input("   Path to local folder of prior-year accepted PDFs: ").strip()
        refs_dir = Path(refs_s)

    model = input("5. Offline evaluator model (default: codex:gpt-6.2-sol): ").strip() or "codex:gpt-6.2-sol"
    ens = input("6. Optional 2nd model for ensemble (press Enter to skip, e.g. codex:gpt-6.2-astra): ").strip() or None
    out_p = input("7. Output report path (default: ./p_accept_report.pdf): ").strip() or "./p_accept_report.pdf"

    ns = argparse.Namespace(
        candidate=cand,
        refs_dir=str(refs_dir),
        venue=venue,
        year=year,
        accept_rate=None,
        k=10,
        permutations=3,
        model=model,
        ensemble_model=ens,
        pipeline="v2",
        no_vision=False,
        no_pairwise=False,
        pairwise_alpha=0.35,
        pairwise_weights=None,
        no_noise_scaling=False,
        weights=None,
        max_chars=None,
        workers=6,
        seed=42,
        checkpoint="./p_accept_cache.jsonl",
        out=out_p,
    )
    print("\nStarting blind P-Accept v2.5 evaluation...\n")
    return cmd_evaluate(ns)


def cmd_install_skill(args: argparse.Namespace) -> int:
    """Install the P-Accept Agent Skill into Codex, Claude Code, Gemini/Antigravity, and/or Cursor."""
    repo_root = Path(__file__).resolve().parents[2]
    src_skill = repo_root / ".agents" / "skills" / "p-accept"
    if not src_skill.exists():
        print(f"Skill directory not found at {src_skill}", file=sys.stderr)
        return 1

    home = Path(args.home).expanduser() if args.home else Path.home()
    targets_map: dict[str, list[tuple[str, Path, bool]]] = {
        "codex": [("Codex CLI", home / ".codex" / "skills" / "p-accept", True)],
        "claude": [("Claude Code", home / ".claude" / "skills" / "p-accept", True)],
        "gemini": [
            ("Gemini CLI / Antigravity", home / ".gemini" / "skills" / "p-accept", True),
            ("Open Agent Skills (~/.agents)", home / ".agents" / "skills" / "p-accept", True),
        ],
        "cursor": [("Cursor Rule", home / ".cursor" / "rules" / "p-accept.mdc", False)],
    }
    selected = list(targets_map.keys()) if args.agent == "all" else [args.agent]
    for agent_key in selected:
        for label, dest, is_dir in targets_map[agent_key]:
            if is_dir:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src_skill, dest)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_skill / "SKILL.md", dest)
            print(f"Installed P-Accept skill for {label} -> {dest}")
    print("\nDone! In Codex, Claude Code, Gemini, Antigravity, or Cursor, just ask:")
    print('  "Use P-Accept to evaluate my draft paper for ICLR 2026."')
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="p-accept", description="Blind peer-anchored calibrated paper acceptance estimator")
    sub = p.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser("presets", help="List local accepted-paper catalogs")
    p_presets.add_argument("--venue", help="Filter by conference acronym")
    p_presets.add_argument("--json", action="store_true", help="Print JSON")
    p_presets.set_defaults(func=cmd_presets)

    p_search = sub.add_parser("search-peers", help="Find same-field accepted papers in a local catalog")
    p_search.add_argument("--candidate", required=True, help="Candidate PDF, text, or Markdown file")
    p_search.add_argument("--venue", required=True, help="Target conference acronym")
    p_search.add_argument("--year", type=int, help="Target submission year")
    p_search.add_argument("--ref-year", type=int, help="Preferred reference year")
    p_search.add_argument("--top", type=int, default=15, help="Number of ranked matches")
    p_search.add_argument("--download-dir", type=Path, help="Download verified PDFs into this directory")
    p_search.add_argument("--k", type=int, default=10, help="Maximum number of PDFs to download")
    p_search.add_argument("--oral-only", action="store_true", help="Restrict matches to tagged Oral / Award papers")
    p_search.add_argument("--json", action="store_true", help="Print JSON")
    p_search.set_defaults(func=cmd_search_peers)

    p_fetch = sub.add_parser("fetch-refs", help="Assemble a reference pool of prior-year accepted papers")
    p_fetch.add_argument("--venue", required=True, help="Target conference acronym (e.g., ICLR, ISCA, ASPLOS)")
    p_fetch.add_argument("--year", type=int, required=True, help="Prior year to fetch accepted papers from")
    p_fetch.add_argument("--count", type=int, default=10, help="Number of reference papers (default: 10)")
    p_fetch.add_argument("--source", choices=["auto", "openalex", "arxiv", "local"], default="auto")
    p_fetch.add_argument("--local-dir", help="Local directory of PDFs when --source local")
    p_fetch.add_argument("--topic", default="", help="Optional topic keyword filter for arXiv")
    p_fetch.add_argument("--out-dir", required=True, help="Output folder for reference PDFs")
    p_fetch.set_defaults(func=cmd_fetch_refs)

    p_blind = sub.add_parser("blind", help="Sanitize, shuffle, and audit a candidate + reference pool")
    p_blind.add_argument("--candidate", required=True, help="Path to candidate PDF or Markdown")
    p_blind.add_argument("--refs-dir", required=True, help="Directory of reference accepted PDFs")
    p_blind.add_argument("--venue", default="", help="Venue name")
    p_blind.add_argument("--k", type=int, default=10, help="Number of reference papers")
    p_blind.add_argument("--max-chars", type=int, default=70000)
    p_blind.add_argument("--out-dir", required=True, help="Output directory for blind papers")
    p_blind.add_argument("--sealed-dir", default=None, help="Directory for sealed identity map")
    p_blind.set_defaults(func=cmd_blind)

    p_eval = sub.add_parser("evaluate", help="Run full blind peer-anchored evaluation & calibrated P(Accept)")
    p_eval.add_argument("--candidate", required=True, help="Path to candidate PDF or Markdown")
    p_eval.add_argument("--refs-dir", default=None, help="Directory of prior-year accepted PDFs (if omitted, auto-fetches via presets, OpenAlex, or arXiv!)")
    p_eval.add_argument("--oral-refs-dir", default=None, help="Optional local folder of top-tier Oral/Award PDFs for Stage 2 standing (defaults to <refs-dir>/oral or preset auto-fetch)")
    p_eval.add_argument("--oral-k", type=int, default=ORAL_K, help=f"Number of disjoint top-tier peers for Stage 2 standing (default: {ORAL_K})")
    p_eval.add_argument("--oral-awards", type=int, default=AWARD_QUOTA, help=f"Target number of official Best/Award ceiling peers in Stage 2 basket (default: {AWARD_QUOTA})")
    p_eval.add_argument("--no-oral", action="store_true", help="Skip Stage 2 top-tier Oral/Award cohort standing even when Stage 1 reaches Accept or Strong Accept")
    p_eval.add_argument("--ref-year", type=int, default=None, help="Prior year for auto-fetched references (default: year - 1)")
    p_eval.add_argument("--ref-topic", default="", help="Optional topic keyword override (auto-extracted from draft by default)")
    p_eval.add_argument("--ref-selection", choices=["topic_matched", "random"], default="topic_matched", help="Peer selection strategy: topic_matched (same subfield, default) or random (venue-wide)")
    p_eval.add_argument("--venue", required=True, help="Target venue name (e.g., ICLR, NeurIPS, ICML, CVPR, ISCA, or any custom venue)")
    p_eval.add_argument("--year", type=int, default=None, help="Optional target venue year")
    p_eval.add_argument("--accept-rate", type=float, default=None, help="Override historical acceptance rate pi_v in (0,1)")
    p_eval.add_argument("--k", type=int, default=10, help="Reference pool size K (default: 10)")
    p_eval.add_argument("--permutations", type=int, default=3, help="Number of blind permutations M (default: 3)")
    p_eval.add_argument("--model", default="codex:gpt-6.2-sol", help="Offline evaluator spec, e.g. codex:gpt-6.2-sol, openai:<model>, gemini:<model>, deepseek:<model>")
    p_eval.add_argument("--ensemble-model", default=None, help="Optional second offline evaluator for 2-model ensembling (e.g., codex:gpt-6.2-astra)")
    p_eval.add_argument("--pipeline", choices=["v1", "v2"], default="v2", help="Pipeline version: v2 (v2.5 70k + vision + veto + pairwise + noise scaling, default) or v1 (16k text-only)")
    p_eval.add_argument("--no-vision", action="store_true", help="Disable blind-masked PDF page images in v2")
    p_eval.add_argument("--joint-dims", action="store_true", help="Rank all 6 aspects in one joint JSON call instead of default KV-cached independent aspect forks")
    p_eval.add_argument("--no-pairwise", action="store_true", help="Disable Stage C 3-anchor direct full-paper Advocate+Skeptic pairwise verification")
    p_eval.add_argument("--no-swap-pairwise", action="store_true", help="Run single-order instead of bidirectional A/B+B/A swapped pairwise duels in Stage C")
    p_eval.add_argument("--pairwise-alpha", type=float, default=0.35, help="Fusion weight on direct pairwise LLR (default: 0.35)")
    p_eval.add_argument("--pairwise-weights", default=None, help="Path to standalone pairwise calibrator JSON")
    p_eval.add_argument("--no-noise-scaling", action="store_true", help="Disable Arbuzov et al. (2026) venue committee-noise slope scaling")
    p_eval.add_argument("--recency-offset", type=float, default=None, help="Logit recency-drift penalty vs prior-year peers (default: -0.45; 0.0 for same-year pools)")
    p_eval.add_argument("--weights", default=None, help="Path to listwise calibration_weights.json")
    p_eval.add_argument("--max-chars", type=int, default=None, help="Max body chars (default: 70000 for v2, 16000 for v1)")
    p_eval.add_argument("--workers", type=int, default=6, help="Parallel workers for Stage A/B/C calls (default: 6)")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--checkpoint", default=None, help="Optional JSONL cache file (default: ~/.cache/p-accept/eval_cache.jsonl)")
    p_eval.add_argument("--no-cache", action="store_true", help="Disable persistent content-hashed dossier/ranking cache")
    p_eval.add_argument("--no-pdf", action="store_true", help="Skip automatic PDF report generation alongside Markdown/JSON")
    p_eval.add_argument("--lang", choices=["en", "zh"], default="en", help="PDF report language: en (English, default) or zh (Simplified Chinese)")
    p_eval.add_argument(
        "--allow-nonstandard-protocol",
        default=None,
        metavar="REASON",
        help="Explicit user-approved reason required to deviate from Standard Protocol (K>=10, M>=3, topic_matched, vision, independent dims, bidirectional pairwise)",
    )
    p_eval.add_argument("--out", default=None, help="Output report path (.md or .pdf; writes .md, .json, and dashboard .pdf)")
    p_eval.set_defaults(func=cmd_evaluate)

    p_pdf = sub.add_parser("render-pdf", help="Render an existing P-Accept evaluation JSON into a dashboard PDF report")
    p_pdf.add_argument("input_json", help="Path to an evaluation .json report")
    p_pdf.add_argument("--out", default=None, help="Output PDF path (default: <input_json>.pdf)")
    p_pdf.add_argument("--title", default=None, help="Optional display title override")
    p_pdf.add_argument("--engine", choices=["auto", "chrome", "matplotlib"], default="auto", help="PDF rendering engine (default: auto)")
    p_pdf.add_argument("--lang", choices=["en", "zh"], default="en", help="PDF report language: en (English, default) or zh (Simplified Chinese)")
    p_pdf.set_defaults(func=cmd_render_pdf)

    p_cal = sub.add_parser("calibrate", help="Fit Bayesian prior-odds calibration weights from OpenReview features")
    p_cal.add_argument("--features-json", required=True)
    p_cal.add_argument("--pipeline", choices=["v1", "v2"], default="v2", help="Feature set to fit (default: v2)")
    p_cal.add_argument("--out", required=True)
    p_cal.set_defaults(func=cmd_calibrate)

    p_wiz = sub.add_parser("wizard", help="Interactive terminal wizard for guided P-Accept evaluation")
    p_wiz.set_defaults(func=cmd_wizard)

    p_skill = sub.add_parser("install-skill", help="Install the P-Accept Agent Skill for Codex, Claude, Gemini/Antigravity, or Cursor")
    p_skill.add_argument(
        "--agent",
        choices=["all", "codex", "claude", "gemini", "cursor"],
        default="all",
        help="Target AI coding agent(s) (default: all)",
    )
    p_skill.add_argument("--home", default=None, help="Optional custom home directory override (useful for testing)")
    p_skill.set_defaults(func=cmd_install_skill)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
