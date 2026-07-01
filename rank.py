"""
rank.py — Redrob Hackathon: Intelligent Candidate Discovery
Track 1: AI Systems & Workflow Innovation Challenge

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

3-Layer Architecture:
    Layer 1: Honeypot Filter  — impossible timeline/skill detection
    Layer 2: TF-IDF Relevance — career-context semantic matching (no internet needed)
    Layer 3: Signals + Career — behavioral intelligence + depth scoring
    Final:   Weighted combo   → top 100 → submission.csv
"""

import json, csv, gzip, re, time, argparse
from datetime import datetime
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Reference date for recency calculations
REFERENCE_DATE = datetime(2026, 6, 30)

# ── JD QUERY (extracted key phrases from job_description.md) ──────────────
JD_QUERY = """
embedding embeddings sentence transformer retrieval retrieval system semantic search
dense retrieval vector database vector search faiss pinecone qdrant weaviate milvus
opensearch elasticsearch hybrid search bm25 ranking ranking system reranking
learning to rank NDCG MRR MAP evaluation framework offline evaluation ab test
recommendation system search relevance llm large language model fine-tuning lora qlora
RAG retrieval augmented production deployment applied ml applied machine learning
shipped deployed production real users at scale product company startup
senior ml engineer ai engineer nlp engineer search engineer applied scientist
""".strip()

# ── RED FLAGS (from JD explicitly) ────────────────────────────────────────
RED_FLAG_TITLES = [
    "marketing manager", "marketing director", "sales manager", "operations manager",
    "customer support", "accountant", "project manager", "hr manager",
    "content writer", "graphic designer", "business analyst", "financial analyst",
    "data entry", "recruiter", "scrum master",
]
SERVICES_FIRMS = [
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "mindtree",
    "dxc technology", "ibm consulting", "l&t infotech",
]
CV_SPEECH_KW = [
    "computer vision", "image classification", "object detection", "ocr",
    "speech recognition", "text to speech", "tts", "asr", "robotics",
    "autonomous driving", "lidar",
]
PRODUCT_INDUSTRIES = [
    "saas", "software", "technology", "fintech", "edtech", "healthtech",
    "e-commerce", "marketplace", "ai", "internet", "consumer tech",
]
PREFERRED_LOCATIONS = ["pune", "noida", "delhi", "mumbai", "bangalore",
                       "bengaluru", "hyderabad", "gurgaon", "india"]

AI_KW = [
    "embedding", "embeddings", "vector", "retrieval", "rag", "ranking", "nlp", "llm",
    "fine-tuning", "finetuning", "faiss", "pinecone", "qdrant", "weaviate", "milvus",
    "semantic", "transformer", "bert", "pytorch", "tensorflow",
    "sentence-transformer", "sentence transformer", "pgvector", "opensearch",
    "elasticsearch", "recommendation", "reranking", "hybrid search", "bm25",
    "information retrieval", "applied ml", "applied machine learning",
]

# ── 1. LOAD ────────────────────────────────────────────────────────────────
def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    mode = "rt" if path.endswith(".gz") else "r"
    with opener(path, mode, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

# ── 2. HONEYPOT DETECTION ─────────────────────────────────────────────────
def is_honeypot(c):
    yoe = c["profile"].get("years_of_experience", 0)
    career = c.get("career_history", [])
    skills = c.get("skills", [])

    # Impossible tenure: total career months > years_of_experience + buffer
    total_months = sum(j.get("duration_months", 0) for j in career)
    if total_months > (yoe + 4) * 12:
        return True

    # Expert skills with 0 months duration (impossible)
    expert_zero = sum(1 for s in skills
                      if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0)
    if expert_zero >= 3:
        return True

    # Implausibly many expert skills (no real person is expert in 15+ things)
    if sum(1 for s in skills if s.get("proficiency") == "expert") > 15:
        return True

    # Check for company founded after candidate's stated start date
    for job in career:
        start = job.get("start_date", "")
        end = job.get("end_date", "")
        dur = job.get("duration_months", 0)
        # Duration mismatch: stated duration vs actual date span
        if start and end:
            try:
                s_date = datetime.strptime(start, "%Y-%m-%d")
                e_date = datetime.strptime(end, "%Y-%m-%d")
                actual_months = (e_date.year - s_date.year) * 12 + (e_date.month - s_date.month)
                if abs(actual_months - dur) > 24:  # >2 year discrepancy
                    return True
            except:
                pass

    return False

# ── 3. CANDIDATE TEXT BUILDER (optimized for TF-IDF weight) ───────────────
def build_text(c):
    p = c["profile"]
    title = p.get("current_title", "")
    headline = p.get("headline", "")
    summary = p.get("summary", "") or ""

    # Boost title and headline by repeating (TF weight increases)
    parts = [title, title, title, headline, headline, summary]

    for job in c.get("career_history", []):
        job_title = job.get("title", "")
        desc = job.get("description", "") or ""
        # Boost job titles too
        parts += [job_title, job_title, desc]

    for s in c.get("skills", []):
        name = s.get("name", "")
        prof = s.get("proficiency", "")
        dur = s.get("duration_months", 0)
        if prof in ("expert",) and dur >= 12:
            parts += [name, name, name, name]  # 4x weight for expert deep skills
        elif prof in ("advanced",) and dur >= 12:
            parts += [name, name, name]         # 3x weight for advanced deep skills
        elif prof in ("intermediate",) and dur >= 6:
            parts += [name, name]               # 2x weight for solid skills
        else:
            parts.append(name)

    # Boost certifications
    for cert in c.get("certifications", []):
        parts.append(cert.get("name", ""))

    return " ".join(parts).lower()

# ── 4. BEHAVIORAL SIGNALS SCORE (now uses all relevant signals) ───────────
def score_signals(c):
    sig = c.get("redrob_signals", {})
    p = c["profile"]
    score = 0.0

    # --- Availability signals ---
    if sig.get("open_to_work_flag"):
        score += 0.15

    notice = sig.get("notice_period_days", 90)
    if notice <= 0:    score += 0.18
    elif notice <= 30: score += 0.15
    elif notice <= 60: score += 0.08
    elif notice <= 90: score += 0.04
    else:              score -= 0.05  # 90+ day notice is a real concern

    # --- Activity recency ---
    try:
        last = datetime.strptime(sig.get("last_active_date", "2020-01-01"), "%Y-%m-%d")
        days = (REFERENCE_DATE - last).days
        if days <= 14:   score += 0.12
        elif days <= 30: score += 0.09
        elif days <= 90: score += 0.05
        elif days > 180: score -= 0.10  # Inactive 6+ months = risky
    except:
        pass

    # --- GitHub activity (shows real engineering work) ---
    gh = sig.get("github_activity_score", -1)
    if gh >= 80:   score += 0.18
    elif gh >= 60: score += 0.13
    elif gh >= 40: score += 0.08
    elif gh >= 10: score += 0.04
    elif gh == -1: score += 0.01  # No GitHub linked, small penalty

    # --- Recruiter responsiveness ---
    rr = sig.get("recruiter_response_rate", 0)
    score += rr * 0.12  # Max 0.12

    # --- Interview & offer reliability (NEW signals) ---
    icr = sig.get("interview_completion_rate", 0)
    if icr >= 0.8:   score += 0.08
    elif icr >= 0.5: score += 0.04
    elif icr < 0.3:  score -= 0.10  # Ghosting interviews is a red flag

    oar = sig.get("offer_acceptance_rate", -1)
    if oar >= 0.7:   score += 0.06
    elif oar >= 0.4: score += 0.03
    elif oar == -1:  pass           # No offer history, neutral
    elif oar < 0.2:  score -= 0.06  # Rejects all offers = not serious

    # --- Profile quality signals (NEW) ---
    pcs = sig.get("profile_completeness_score", 0)
    if pcs >= 90:   score += 0.05
    elif pcs >= 70: score += 0.02

    # --- Market demand signals (NEW) ---
    saved = sig.get("saved_by_recruiters_30d", 0)
    if saved >= 5:  score += 0.05
    elif saved >= 2: score += 0.02

    # Response speed
    avg_resp = sig.get("avg_response_time_hours", 48)
    if avg_resp <= 4:    score += 0.04
    elif avg_resp <= 12: score += 0.02

    # --- Location preference ---
    loc = (p.get("location", "") + " " + p.get("country", "")).lower()
    if any(x in loc for x in ["pune", "noida"]):
        score += 0.08
    elif any(x in loc for x in PREFERRED_LOCATIONS):
        score += 0.04

    if sig.get("willing_to_relocate"):
        score += 0.03

    # --- Salary expectation fit ---
    sal = sig.get("expected_salary_range_inr_lpa", {})
    country = p.get("country", "").lower()
    if country != "india":
        score += 0.04  # International can relocate, usually less salary pressure
    elif sal.get("max", 999) <= 60:
        score += 0.06  # Within budget
    elif sal.get("max", 999) <= 100:
        score += 0.03
    elif sal.get("max", 999) > 150:
        score -= 0.03  # May be too expensive

    # --- Verification signals (trust) ---
    if sig.get("verified_email") and sig.get("verified_phone"):
        score += 0.02
    if sig.get("linkedin_connected"):
        score += 0.01

    return min(max(score, 0.0), 1.0)

# ── 5. CAREER DEPTH SCORE ─────────────────────────────────────────────────
def score_career(c):
    p = c["profile"]
    career = c.get("career_history", [])
    skills = c.get("skills", [])
    score = 0.0

    # --- Years of experience (JD says 5-9 yrs ideal) ---
    yoe = p.get("years_of_experience", 0)
    if 5 <= yoe <= 9:    score += 0.20
    elif 4 <= yoe <= 12: score += 0.12
    elif 3 <= yoe < 4:   score += 0.06
    elif yoe > 15:       score -= 0.05  # Overqualified, might be title-trapped

    # --- Current title quality ---
    title = p.get("current_title", "").lower()
    good_titles = [
        "ml engineer", "machine learning", "ai engineer", "nlp engineer",
        "applied scientist", "research engineer", "recommendation",
        "search engineer", "data scientist", "applied ml", "senior engineer",
        "lead engineer", "staff engineer", "principal engineer",
    ]
    if any(t in title for t in good_titles): score += 0.15
    if any(rf in title for rf in RED_FLAG_TITLES): score -= 0.30

    # --- Services firm penalty ---
    firms = [j.get("company", "").lower() for j in career]
    svc = sum(1 for f in firms if any(s in f for s in SERVICES_FIRMS))
    if career and svc == len(career): score -= 0.20  # All services, no product
    elif svc > 0:                     score -= 0.05

    # --- Product company experience boost ---
    for job in career:
        ind = job.get("industry", "").lower()
        if any(pi in ind for pi in PRODUCT_INDUSTRIES):
            score += min(job.get("duration_months", 0) / 60, 0.15)

    # --- Job tenure / title-chaser detection ---
    if len(career) >= 2:
        avg = sum(j.get("duration_months", 12) for j in career) / len(career)
        if avg >= 36:   score += 0.12  # Loyal, stable
        elif avg >= 24: score += 0.08
        elif avg >= 18: score += 0.04
        elif avg < 12:  score -= 0.12  # Job hopper / title chaser

    # --- Deep AI skill match ---
    deep = sum(1 for s in skills
               if any(k in s.get("name", "").lower() for k in AI_KW)
               and s.get("duration_months", 0) >= 12
               and s.get("proficiency", "") in ("intermediate", "advanced", "expert"))
    score += min(deep * 0.04, 0.20)

    # --- Skill assessment scores (NEW) ---
    assessments = c.get("redrob_signals", {}).get("skill_assessment_scores", {})
    if assessments:
        ai_assessments = [v for k, v in assessments.items()
                          if any(kw in k.lower() for kw in AI_KW)]
        if ai_assessments:
            avg_assess = sum(ai_assessments) / len(ai_assessments)
            if avg_assess >= 80:   score += 0.08
            elif avg_assess >= 60: score += 0.04

    # --- CV / Speech / Robotics penalty (not what JD needs) ---
    sk_text = " ".join(s.get("name", "").lower() for s in skills)
    cr_text = " ".join(j.get("description", "").lower() for j in career)
    if sum(1 for k in CV_SPEECH_KW if k in sk_text or k in cr_text) >= 3:
        score -= 0.10

    # --- Research-heavy vs shipping-heavy ---
    prod = sum(1 for k in ["production", "deployed", "shipped", "real users", "at scale",
                            "launched", "prod", "serving", "inference"]
               if k in cr_text)
    res  = sum(1 for k in ["research", "paper", "publication", "lab", "academic", "phd"]
               if k in cr_text)
    if res > prod and res >= 3: score -= 0.10

    # --- Open-source contributions (JD explicitly values this) ---
    if c.get("redrob_signals", {}).get("github_activity_score", -1) >= 50:
        score += 0.04  # Small additional career depth boost for open-source

    return max(min(score, 1.0), 0.0)

# ── 6. REASONING GENERATOR (improved: honest concerns, rank-consistent) ────
def make_reasoning(c, tfidf_s, sig_s, career_s, final_score, rank, is_hp, penalized_reasons):
    p = c["profile"]
    sig = c.get("redrob_signals", {})
    skills = c.get("skills", [])
    career = c.get("career_history", [])
    yoe = p.get("years_of_experience", 0)
    title = p.get("current_title", "")
    company = p.get("current_company", "")
    loc = p.get("location", "")

    ai_skills = [s["name"] for s in skills
                 if any(k in s.get("name", "").lower() for k in AI_KW)
                 and s.get("duration_months", 0) >= 6
                 and s.get("proficiency", "") in ("intermediate", "advanced", "expert")]

    notice = sig.get("notice_period_days", 90)
    gh = sig.get("github_activity_score", -1)
    icr = sig.get("interview_completion_rate", 0)
    oar = sig.get("offer_acceptance_rate", -1)
    last = sig.get("last_active_date", "")
    open_w = sig.get("open_to_work_flag", False)

    # Base: candidate identity
    parts = [f"{yoe:.0f}yr exp as {title} at {company}."]

    # Core skills (top 3)
    if ai_skills:
        parts.append(f"Core AI skills: {', '.join(ai_skills[:3])}.")

    # Positive signals
    positives = []
    if open_w: positives.append("actively open to work")
    if notice <= 30: positives.append(f"notice {notice}d")
    if gh >= 50: positives.append(f"github {gh:.0f}/100")
    if icr >= 0.8: positives.append(f"interview rate {icr:.0%}")
    if sig.get("saved_by_recruiters_30d", 0) >= 3:
        positives.append(f"saved by {sig['saved_by_recruiters_30d']} recruiters")
    if positives:
        parts.append("Signals: " + ", ".join(positives) + ".")

    # Honest concerns (critical for Stage 4 manual review)
    concerns = list(penalized_reasons)  # pre-computed penalties
    if notice > 90: concerns.append(f"notice {notice}d is high")
    if last and last < "2026-01-01": concerns.append("inactive 6+ months")
    if gh == -1: concerns.append("no GitHub linked")
    if icr < 0.3 and icr > 0: concerns.append(f"low interview attendance {icr:.0%}")
    if oar != -1 and oar < 0.2: concerns.append("rejects most offers")
    country = p.get("country", "").lower()
    if country not in ["india", ""] and not sig.get("willing_to_relocate"):
        concerns.append(f"based in {loc}, not relocating")
    if concerns:
        parts.append("Concerns: " + "; ".join(concerns) + ".")

    return " ".join(parts)[:500]

# ── 7. MAIN ───────────────────────────────────────────────────────────────
def main(candidates_path, output_path):
    t0 = time.time()

    print(f"[{time.time()-t0:.0f}s] Loading candidates...")
    cands = load(candidates_path)
    print(f"[{time.time()-t0:.0f}s] {len(cands)} candidates loaded")

    print(f"[{time.time()-t0:.0f}s] Honeypot detection...")
    hp_set = {c["candidate_id"] for c in cands if is_honeypot(c)}
    print(f"[{time.time()-t0:.0f}s] {len(hp_set)} honeypots detected")

    print(f"[{time.time()-t0:.0f}s] Building TF-IDF index...")
    corpus = [build_text(c) for c in cands]
    vec = TfidfVectorizer(
        max_features=20000,       # More features = better recall
        ngram_range=(1, 2),       # Unigrams + bigrams ("vector search" matters)
        min_df=2,                 # Filter very rare terms
        sublinear_tf=True,        # Log-scale TF to reduce dominance of high-freq terms
    )
    X = vec.fit_transform(corpus)
    qvec = vec.transform([JD_QUERY])
    tfidf_raw = linear_kernel(qvec, X).flatten()
    tfidf_max = tfidf_raw.max() or 1.0
    tfidf_norm = tfidf_raw / tfidf_max
    print(f"[{time.time()-t0:.0f}s] TF-IDF done")

    print(f"[{time.time()-t0:.0f}s] Scoring all {len(cands)} candidates...")
    results = []
    skipped = 0
    for i, c in enumerate(cands):
        cid = c.get("candidate_id", f"UNKNOWN_{i}")
        try:
            hp = cid in hp_set

            t_score = tfidf_norm[i]
            s_score = score_signals(c)
            d_score = score_career(c)

            # Weighted combination: TF-IDF relevance > behavioral signals > career depth
            final = (0.40 * t_score + 0.35 * s_score + 0.25 * d_score)

            # Honeypots get crushed to the bottom (but not fully 0 so they still sort)
            if hp:
                final *= 0.02

            results.append((cid, final, t_score, s_score, d_score, hp, c))
        except Exception as e:
            # A single malformed/incomplete record must never crash a 100K-candidate run.
            # Log and skip rather than fail the whole batch (production-safety requirement).
            skipped += 1
            print(f"  [WARN] Skipped {cid} due to malformed data: {e}")

    if skipped:
        print(f"[{time.time()-t0:.0f}s] {skipped} malformed candidate(s) skipped safely")

    # IMPROVED: Deterministic tie-breaking by candidate_id ascending (spec requirement)
    results.sort(key=lambda x: (-x[1], x[0]))
    top100 = results[:100]

    hp_in_top = sum(1 for r in top100 if r[5])
    print(f"[{time.time()-t0:.0f}s] Honeypots in top 100: {hp_in_top} (must be <= 10 to pass)")
    if hp_in_top > 10:
        print("WARNING: Too many honeypots in top 100! Check honeypot detection logic.")

    print(f"[{time.time()-t0:.0f}s] Writing CSV...")
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (cid, final, t, s, d, hp, c) in enumerate(top100, 1):
            # Compute penalized reasons for honest reasoning
            penalized = []
            career = c.get("career_history", [])
            p = c["profile"]
            firms = [j.get("company", "").lower() for j in career]
            svc = sum(1 for f in firms if any(sv in f for sv in SERVICES_FIRMS))
            if career and svc == len(career):
                penalized.append("entire career at services firms")
            if len(career) >= 2:
                avg = sum(j.get("duration_months", 12) for j in career) / len(career)
                if avg < 12:
                    penalized.append("short avg job tenure (job hopper)")
            if hp:
                penalized.append("honeypot candidate (suppressed)")

            reasoning = make_reasoning(c, t, s, d, final, rank, hp, penalized)
            w.writerow([cid, rank, round(final, 6), reasoning])

    elapsed = time.time() - t0
    print(f"\n[DONE] Done in {elapsed:.1f}s -- well within 5min budget!")
    print(f"[OUTPUT] {output_path}")
    print(f"\n=== TOP 10 CANDIDATES ===")
    for rank, (cid, final, t, s, d, hp, c) in enumerate(top100[:10], 1):
        p = c["profile"]
        print(f"  #{rank:>3} {cid} | {p['current_title']:<40} @ {p['current_company']:<25} | "
              f"final={final:.4f}  tfidf={t:.3f}  sig={s:.3f}  career={d:.3f}")
    print(f"\n=== SCORE DISTRIBUTION (top 100) ===")
    scores = [r[1] for r in top100]
    print(f"  Max:  {max(scores):.4f}")
    print(f"  Min:  {min(scores):.4f}")
    print(f"  Mean: {sum(scores)/len(scores):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", default="./candidates.jsonl")
    parser.add_argument("--out", default="./submission.csv")
    args = parser.parse_args()
    main(args.candidates, args.out)
