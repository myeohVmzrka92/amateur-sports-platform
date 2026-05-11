"""Synthetic athlete data generator for the Amateur Sports Talent Scouting Platform.

Generates realistic athlete profiles with social media metrics, achievements,
and ground-truth career pathway labels derived from rule-based signals with
controlled noise for ML training validation.
"""

import numpy as np
import pandas as pd
from uuid import uuid4

SPORTS = ["badminton", "basketball", "football", "athletics", "swimming", "volleyball", "table_tennis", "martial_arts"]
COUNTRIES = ["SG", "TH", "MY", "ID", "PH", "VN", "KH", "MM", "LA", "BN"]

CLUSTER_LABELS = ["Competitive Athletes", "Social Media Active", "Coaching-Focused", "Brand-Ready", "Emerging Talent"]

FIRST_NAMES = [
    "Arjun", "Priya", "Wei", "Siti", "Nguyen", "Tan", "Kim", "Rizky", "Maria",
    "Somsak", "Ahmad", "Lin", "Kumar", "Fatimah", "Joko", "Santos", "Aung",
    "Budi", "Nurul", "Chen", "Ravi", "Linh", "Patcharin", "Mohd", "Jessica",
    "Thanh", "Farah", "Bayu", "Siriwan", "Marco", "Anh", "Dewi", "Putri",
    "Zaw", "Htet", "Nisha", "Krit", "Siti", "Dang", "Rosita",
]

LAST_NAMES = [
    "Tanaka", "Wong", "Nguyen", "Santoso", "Reyes", "Pham", "Lim", "Hernandez",
    "Kumar", "Binti", "Wijaya", "Cruz", "Aung", "Susanto", "Chai", "Patel",
    "Tran", "Garcia", "Ong", "Pereira", "Singh", "Lopez", "Chen", "Mendoza",
    "Rahman", "Villanueva", "Htun", "Pratama", "Boon", "Aquino",
]


ATHLETE_PROFILES = {
    "competitive": {
        "competition_tier": (4, 5), "performance_percentile": (70, 95),
        "follower_count": (9.0, 1.0), "engagement_rate": (0.04, 0.08),
        "posting_freq": (2.5, 1.0), "video_ratio": (0.4, 0.15),
        "brand_mentions": (0.05, 0.05), "coaching_keywords": (0.03, 0.03),
        "growth_rate": (0.03, 0.02), "production_quality": (0.5, 0.15),
        "collab_tags": (1, 1), "age_range": (16, 28),
    },
    "social_media": {
        "competition_tier": (0, 2), "performance_percentile": (10, 40),
        "follower_count": (10.5, 1.5), "engagement_rate": (0.08, 0.06),
        "posting_freq": (6.0, 2.0), "video_ratio": (0.75, 0.1),
        "brand_mentions": (0.10, 0.08), "coaching_keywords": (0.02, 0.02),
        "growth_rate": (0.05, 0.04), "production_quality": (0.75, 0.1),
        "collab_tags": (5, 2), "age_range": (17, 30),
    },
    "coaching": {
        "competition_tier": (1, 3), "performance_percentile": (30, 60),
        "follower_count": (8.0, 1.0), "engagement_rate": (0.03, 0.03),
        "posting_freq": (3.5, 1.5), "video_ratio": (0.5, 0.15),
        "brand_mentions": (0.03, 0.03), "coaching_keywords": (0.18, 0.08),
        "growth_rate": (0.01, 0.02), "production_quality": (0.45, 0.15),
        "collab_tags": (2, 1), "age_range": (24, 32),
    },
    "brand_ready": {
        "competition_tier": (1, 3), "performance_percentile": (20, 50),
        "follower_count": (11.0, 1.2), "engagement_rate": (0.07, 0.05),
        "posting_freq": (5.0, 1.5), "video_ratio": (0.65, 0.12),
        "brand_mentions": (0.30, 0.10), "coaching_keywords": (0.02, 0.02),
        "growth_rate": (0.04, 0.03), "production_quality": (0.70, 0.1),
        "collab_tags": (6, 2), "age_range": (18, 29),
    },
    "emerging": {
        "competition_tier": (0, 2), "performance_percentile": (5, 30),
        "follower_count": (7.5, 1.0), "engagement_rate": (0.03, 0.03),
        "posting_freq": (2.0, 1.0), "video_ratio": (0.35, 0.15),
        "brand_mentions": (0.02, 0.02), "coaching_keywords": (0.03, 0.03),
        "growth_rate": (0.06, 0.04), "production_quality": (0.35, 0.15),
        "collab_tags": (1, 1), "age_range": (16, 22),
    },
}


def _generate_athlete_profile(idx: int, rng: np.random.Generator) -> dict:
    sport = SPORTS[idx % len(SPORTS)]
    country = COUNTRIES[rng.integers(0, len(COUNTRIES))]

    # Pick a profile with some noise — 80% follow profile, 20% are mixed
    profile_names = list(ATHLETE_PROFILES.keys())
    if rng.random() < 0.80:
        profile_name = profile_names[idx % len(profile_names)]
    else:
        profile_name = rng.choice(profile_names)
    profile = ATHLETE_PROFILES[profile_name]

    age = int(rng.integers(profile["age_range"][0], profile["age_range"][1] + 1))
    follower_count = int(rng.lognormal(profile["follower_count"][0], profile["follower_count"][1]))
    follower_count = max(100, min(follower_count, 2_000_000))

    eng_mean, eng_std = profile["engagement_rate"]
    engagement_rate = round(max(0.005, min(0.25, rng.normal(eng_mean, eng_std))), 4)

    pf_mean, pf_std = profile["posting_freq"]
    posting_freq = round(max(0.5, rng.normal(pf_mean, pf_std)), 1)

    vr_mean, vr_std = profile["video_ratio"]
    video_ratio = round(max(0.05, min(0.98, rng.normal(vr_mean, vr_std))), 2)

    gr_mean, gr_std = profile["growth_rate"]
    growth_rate = round(float(rng.normal(gr_mean, gr_std)), 4)
    growth_acceleration = round(float(rng.normal(0, 0.005)), 5)

    bm_mean, bm_std = profile["brand_mentions"]
    brand_mentions = round(max(0.0, rng.normal(bm_mean, bm_std)), 3)

    ck_mean, ck_std = profile["coaching_keywords"]
    coaching_keywords = round(max(0.0, rng.normal(ck_mean, ck_std)), 3)

    ct_mean, ct_std = profile["collab_tags"]
    collab_tags = max(0, int(rng.normal(ct_mean, ct_std)))

    ctier_low, ctier_high = profile["competition_tier"]
    competition_tier = int(rng.integers(ctier_low, ctier_high + 1))

    pp_low, pp_high = profile["performance_percentile"]
    performance_percentile = round(float(rng.uniform(pp_low, pp_high)), 1) if competition_tier > 0 else None

    pq_mean, pq_std = profile["production_quality"]
    production_quality = round(max(0.1, min(0.99, rng.normal(pq_mean, pq_std))), 2)

    save_rate = round(float(rng.beta(1.5, 8)), 4)
    share_rate = round(float(rng.beta(1, 10)), 4)
    comment_to_like = round(float(rng.beta(2, 8)), 3)

    first_name = FIRST_NAMES[rng.integers(0, len(FIRST_NAMES))]
    last_name = LAST_NAMES[rng.integers(0, len(LAST_NAMES))]

    lat = float(rng.uniform(-8.0, 20.0))
    lon = float(rng.uniform(95.0, 120.0))

    achievements = []
    if competition_tier >= 3:
        achievements.append({"type": "national_championship", "year": 2024 - rng.integers(0, 3)})
    if competition_tier >= 2:
        achievements.append({"type": "regional_medal", "medal": rng.choice(["gold", "silver", "bronze"])})

    return {
        "athlete_id": str(uuid4()),
        "name": f"{first_name} {last_name}",
        "sport": sport,
        "country": country,
        "age": age,
        "date_of_birth": f"{2026 - age}-{rng.integers(1,13):02d}-{rng.integers(1,29):02d}",
        "latitude": lat,
        "longitude": lon,
        "instagram_handle": f"@{first_name.lower()}{idx}",
        "tiktok_handle": f"@{first_name.lower()}.{last_name.lower()}" if rng.random() > 0.3 else None,
        "follower_count": follower_count,
        "engagement_rate": engagement_rate,
        "posting_frequency": posting_freq,
        "video_to_image_ratio": video_ratio,
        "growth_rate": growth_rate,
        "growth_acceleration": growth_acceleration,
        "brand_mention_freq": brand_mentions,
        "coaching_keyword_density": coaching_keywords,
        "collaboration_tags": collab_tags,
        "save_rate": save_rate,
        "share_rate": share_rate,
        "comment_to_like_ratio": comment_to_like,
        "production_quality": production_quality,
        "competition_tier": competition_tier,
        "performance_percentile": performance_percentile,
        "achievements": achievements,
        "profile_completeness": round(float(rng.uniform(0.4, 1.0)), 2),
        "availability_signals": {
            "open_to_sponsorship": bool(rng.random() > 0.4),
            "looking_for_academy": bool(rng.random() > 0.5),
        },
    }


def _compute_ground_truth_labels(profile: dict, rng: np.random.Generator, noise_rate: float = 0.12) -> dict:
    """Rule-based ground truth labels with controlled noise.

    These rules are the "known structure" that XGBoost should recover via SHAP.
    Adding noise tests whether the model can learn signal through noise.
    """
    p_professional = 0.1
    p_coach = 0.1
    p_creator = 0.1
    p_ambassador = 0.1
    p_fitness = 0.1

    # Professional Athlete: high competition tier, high performance percentile
    if profile["competition_tier"] >= 4:
        p_professional += 0.55
    elif profile["competition_tier"] >= 3:
        p_professional += 0.3
    if profile["performance_percentile"] and profile["performance_percentile"] > 70:
        p_professional += 0.2
    if profile["age"] < 22:
        p_professional += 0.1

    # Coach/Instructor: high coaching keywords, lower competition tier, older
    if profile["coaching_keyword_density"] > 0.12:
        p_coach += 0.4
    if profile["age"] > 25:
        p_coach += 0.2
    if profile["competition_tier"] <= 2:
        p_coach += 0.15

    # Content Creator: high video ratio, high posting frequency, high engagement
    if profile["video_to_image_ratio"] > 0.6:
        p_creator += 0.3
    if profile["posting_frequency"] > 4:
        p_creator += 0.2
    if profile["engagement_rate"] > 0.05:
        p_creator += 0.2
    if profile["production_quality"] > 0.6:
        p_creator += 0.15

    # Brand Ambassador: high followers, high brand mentions, high engagement
    if profile["follower_count"] > 50000:
        p_ambassador += 0.35
    elif profile["follower_count"] > 10000:
        p_ambassador += 0.15
    if profile["brand_mention_freq"] > 0.15:
        p_ambassador += 0.3
    if profile["engagement_rate"] > 0.04:
        p_ambassador += 0.15
    if profile["collaboration_tags"] > 3:
        p_ambassador += 0.1

    # Fitness/Wellness Entrepreneur: moderate coaching + moderate content
    if 0.05 < profile["coaching_keyword_density"] < 0.2:
        p_fitness += 0.25
    if profile["posting_frequency"] > 2:
        p_fitness += 0.15
    if profile["engagement_rate"] > 0.03:
        p_fitness += 0.15
    if profile["age"] > 23:
        p_fitness += 0.1

    labels = {
        "professional_athlete": min(1.0, p_professional),
        "coach_instructor": min(1.0, p_coach),
        "content_creator": min(1.0, p_creator),
        "brand_ambassador": min(1.0, p_ambassador),
        "fitness_wellness": min(1.0, p_fitness),
    }

    # Apply noise: flip label with probability noise_rate
    for key in labels:
        if rng.random() < noise_rate:
            labels[key] = 1.0 - labels[key]
        labels[key] = round(labels[key], 4)

    return labels


def generate_athletes(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic athlete profiles with ground truth labels."""
    rng = np.random.default_rng(seed)
    records = []

    for i in range(n):
        profile = _generate_athlete_profile(i, rng)
        labels = _compute_ground_truth_labels(profile, rng)
        profile.update(labels)
        records.append(profile)

    df = pd.DataFrame(records)
    return df


def get_athlete_sport_stats(df: pd.DataFrame) -> dict:
    """Compute per-sport normalization statistics for feature engineering."""
    stats = {}
    for sport in df["sport"].unique():
        sport_df = df[df["sport"] == sport]
        stats[sport] = {
            "engagement_rate_mean": sport_df["engagement_rate"].mean(),
            "engagement_rate_std": sport_df["engagement_rate"].std() or 1.0,
            "follower_count_mean": sport_df["follower_count"].mean(),
            "follower_count_std": sport_df["follower_count"].std() or 1.0,
        }
    return stats
