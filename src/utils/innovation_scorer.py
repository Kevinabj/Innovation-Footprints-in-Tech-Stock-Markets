"""
Innovation Scorer Utility
=========================

Functions for calculating innovation scores based on stock market reactions
to technology and healthcare events.

Usage:
    from src.utils.innovation_scorer import score_new_innovation, calculate_innovation_score

Example:
    result = score_new_innovation(
        event_name="AI Product Launch",
        cumulative_return_30d=12.5,
        event_day_return=3.2,
        pre_volatility=2.5,
        post_volatility=2.0,
        volume_change_pct=35.0
    )
    print(f"Score: {result['Score']} - {result['Category']}")
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Any


def score_new_innovation(
    event_name: str,
    cumulative_return_30d: float,
    event_day_return: float,
    pre_volatility: float,
    post_volatility: float,
    volume_change_pct: float,
    winner_ratio: Optional[float] = None
) -> Dict[str, Any]:
    """
    Score a new innovation event using our framework.
    
    Parameters
    ----------
    event_name : str
        Name of the event
    cumulative_return_30d : float
        30-day cumulative return (%)
    event_day_return : float
        Return on event day (%)
    pre_volatility : float
        Pre-event volatility (%)
    post_volatility : float
        Post-event volatility (%)
    volume_change_pct : float
        Volume change (%)
    winner_ratio : float, optional
        For sector events, fraction of companies with positive returns (0-1)
    
    Returns
    -------
    dict
        Dictionary with keys: Event, Score, Category, Breakdown
    
    Examples
    --------
    >>> result = score_new_innovation(
    ...     event_name="AI Product Launch",
    ...     cumulative_return_30d=12.5,
    ...     event_day_return=3.2,
    ...     pre_volatility=2.5,
    ...     post_volatility=2.0,
    ...     volume_change_pct=35.0
    ... )
    >>> print(result['Category'])
    '✅ Strong Innovation'
    """
    score = 0
    breakdown = {}
    
    # Component 1: Return magnitude (up to 30 points)
    return_pts = np.clip(cumulative_return_30d, -15, 30)
    score += return_pts
    breakdown['Return Magnitude'] = f"{return_pts:.1f} pts"
    
    # Component 2: Positive return bonus (20 points)
    if cumulative_return_30d > 0:
        score += 20
        breakdown['Positive Return Bonus'] = "20 pts"
    else:
        breakdown['Positive Return Bonus'] = "0 pts"
    
    # Component 3: Momentum - sustained gains (15 points)
    if cumulative_return_30d > event_day_return:
        score += 15
        breakdown['Momentum'] = "15 pts (sustained)"
    else:
        breakdown['Momentum'] = "0 pts"
    
    # Component 4: Volatility stabilization (up to 10 points)
    vol_change = post_volatility - pre_volatility
    if vol_change < 0:
        score += 10
        breakdown['Volatility'] = "10 pts (decreased)"
    elif vol_change < 0.5:
        score += 5
        breakdown['Volatility'] = "5 pts (stable)"
    else:
        breakdown['Volatility'] = "0 pts (increased)"
    
    # Component 5: Volume conviction (up to 10 points)
    if volume_change_pct > 20:
        score += 10
        breakdown['Volume'] = "10 pts (high conviction)"
    elif volume_change_pct > 0:
        score += 5
        breakdown['Volume'] = "5 pts (moderate)"
    else:
        breakdown['Volume'] = "0 pts (decreased)"
    
    # Sector bonus (if applicable)
    if winner_ratio is not None:
        sector_pts = winner_ratio * 20  # Up to 20 bonus points
        score += sector_pts
        breakdown['Sector Winner Ratio'] = f"{sector_pts:.1f} pts ({winner_ratio*100:.0f}% winners)"
    
    # Categorize
    if score >= 60:
        category = '🌟 Transformative Innovation'
    elif score >= 40:
        category = '✅ Strong Innovation'
    elif score >= 20:
        category = '🔶 Moderate Innovation'
    else:
        category = '❌ Weak/Failed Innovation'
    
    return {
        'Event': event_name,
        'Score': round(score, 1),
        'Category': category,
        'Breakdown': breakdown
    }


def calculate_innovation_score(row: pd.Series) -> float:
    """
    Calculate innovation score for a DataFrame row (single-company events).
    
    Parameters
    ----------
    row : pd.Series
        Row containing: Cumulative_Return_30d, Event_Day_Return, 
        Pre_Event_Volatility, Post_Event_Volatility, Volume_Change_Pct
    
    Returns
    -------
    float
        Innovation score (0-85 typical range)
    """
    score = 0
    ret_30d = row.get('Cumulative_Return_30d', 0)
    event_day_ret = row.get('Event_Day_Return', 0)
    pre_vol = row.get('Pre_Event_Volatility', 0)
    post_vol = row.get('Post_Event_Volatility', 0)
    vol_change = row.get('Volume_Change_Pct', 0)
    
    if pd.isna(ret_30d):
        return np.nan
    
    # Return magnitude
    score += np.clip(ret_30d, -15, 30)
    
    # Positive return bonus
    if ret_30d > 0:
        score += 20
    
    # Momentum
    if not pd.isna(event_day_ret) and ret_30d > event_day_ret:
        score += 15
    
    # Volatility
    if not pd.isna(pre_vol) and not pd.isna(post_vol):
        vol_diff = post_vol - pre_vol
        if vol_diff < 0:
            score += 10
        elif vol_diff < 0.5:
            score += 5
    
    # Volume
    if not pd.isna(vol_change):
        if vol_change > 20:
            score += 10
        elif vol_change > 0:
            score += 5
    
    return score


def calculate_sector_innovation_score(row: pd.Series) -> float:
    """
    Calculate innovation score for sector-wide events.
    
    Parameters
    ----------
    row : pd.Series
        Row containing: Winner_Ratio, Cumulative_Return_30d
    
    Returns
    -------
    float
        Sector innovation score
    """
    score = 0
    winner_ratio = row.get('Winner_Ratio', 0.5)
    ret_30d = row.get('Cumulative_Return_30d', 0)
    
    if pd.isna(ret_30d):
        return np.nan
    
    # Winner ratio contribution (up to 50 points)
    score += winner_ratio * 50
    
    # Positive return bonus (25 points)
    if ret_30d > 0:
        score += 25
    
    # Return magnitude (up to 25 points)
    score += np.clip(ret_30d * 2, -10, 25)
    
    return score


def get_score_category(score: float) -> tuple:
    """
    Get category label and color for a given score.
    
    Parameters
    ----------
    score : float
        Innovation score
    
    Returns
    -------
    tuple
        (category_label, color_hex)
    """
    if score >= 60:
        return ('🌟 Transformative', '#4ade80')
    elif score >= 40:
        return ('✅ Strong Innovation', '#60a5fa')
    elif score >= 20:
        return ('🔶 Moderate', '#fbbf24')
    else:
        return ('❌ Weak/Negative', '#f87171')


def print_score_breakdown(result: Dict[str, Any]) -> None:
    """
    Pretty-print a score result with breakdown.
    
    Parameters
    ----------
    result : dict
        Result from score_new_innovation()
    """
    print(f"\nEvent: {result['Event']}")
    print(f"Innovation Score: {result['Score']}")
    print(f"Category: {result['Category']}")
    print(f"\nScore Breakdown:")
    for component, pts in result['Breakdown'].items():
        print(f"   • {component}: {pts}")
