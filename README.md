# India.Runs Data & AI Challenge: Intelligent Candidate Discovery
**Track 1: AI Systems & Workflow Innovation Challenge**

## Overview
This repository contains the solution for the Redrob India.Runs Data & AI Challenge. The goal is to build an intelligent candidate discovery system that ranks 100,000 candidates based on a specific job description for an AI/Search Engineer role, adhering to a strict 5-minute CPU-only execution limit.

## Approach
Our solution employs a highly optimized, 3-layer architecture designed for speed and precision without relying on computationally expensive LLMs or heavy embedding models.

### 1. Honeypot Filter (Rule-Based Filtering)
Detects mathematically impossible candidate profiles or severe red flags:
*   Impossible tenure (career months > total years of experience + buffer).
*   "Expert" proficiency skills with 0 months of experience.
*   Implausibly high number of expert skills (>15).
*   Timeline discrepancies (company founded after start date, or duration mismatch).
*   **Result**: Honeypot candidates are severely penalized (score multiplied by 0.02) to keep them at the absolute bottom of the rankings while still maintaining a valid CSV structure.

### 2. Semantic Relevance Scoring (TF-IDF)
Matches candidate context to the core requirements of the job description:
*   Extracts key terms from the JD (e.g., *embeddings, vector search, Qdrant, RAG, applied ML*).
*   Builds a weighted text representation for each candidate by repeating important fields (titles, deep expert skills) to artificially boost their TF-IDF weight.
*   Uses a `TfidfVectorizer` with 20,000 max features, bigrams, and sublinear TF to compute cosine similarity against the JD query.
*   **Result**: A fast, robust semantic match score (`t_score`).

### 3. Behavioral & Career Depth Scoring
Leverages the 23 `redrob_signals` and career history for nuanced quality assessment:
*   **Availability & Activity**: Rewards `open_to_work`, short notice periods (penalizes >90 days), and recent platform activity.
*   **Market Signals**: Rewards high `interview_completion_rate`, `offer_acceptance_rate`, and `saved_by_recruiters_30d`.
*   **Career Quality**: Boosts scores for product company experience and open-source contributions (`github_activity_score`). Penalizes "title-chasers" (avg job tenure < 12 months), candidates with only IT services firm experience, and profiles overly focused on CV/Speech/Robotics instead of NLP/Search.
*   **Result**: Combined `s_score` (signals) and `d_score` (depth).

### Final Ranking
The final score is a weighted combination:
`Final Score = (0.40 * TF-IDF) + (0.35 * Signals) + (0.25 * Career Depth)`

*Tie-breaking is strictly deterministic based on `candidate_id` ascending, per the challenge rules.*

## Execution Instructions

1.  **Install Requirements**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Ranking Script**
    Assuming `candidates.jsonl` is in the same directory:
    ```bash
    python rank.py --candidates candidates.jsonl --out submission.csv
    ```
    *Note: The script processes 100,000 candidates in ~111 seconds on a standard CPU.*

3.  **Convert to XLSX (Optional, for portal submission)**
    ```bash
    python convert_to_xlsx.py
    ```

## Reasoning Generation
The system generates a human-readable 500-character reasoning string for the top 100 candidates. This reasoning explicitly highlights positive traits (e.g., *github 95/100, notice 15d*) but crucially, it also outputs **honest concerns** (e.g., *notice 120d is high, short avg job tenure*) to ensure transparency and trust in the ranking model.
