"""Display and outcome definitions for independently scored football markets."""

# Each tuple is (stable key, display label, probability column, actual event key).
FEATURE_GROUPS = {
    "Full-time result (1X2)": [
        ("home_win", "Home win", "P_HOME", "HOME_WIN"),
        ("draw", "Draw", "P_DRAW", "DRAW"),
        ("away_win", "Away win", "P_AWAY", "AWAY_WIN"),
    ],
    "Double chance": [
        ("home_draw", "Home win or draw (1X)", "P_HOME_OR_DRAW", "HOME_DRAW"),
        ("draw_away", "Draw or away win (X2)", "P_DRAW_OR_AWAY", "DRAW_AWAY"),
        ("home_away", "Either team to win (12)", "P_HOME_OR_AWAY", "HOME_AWAY"),
    ],
    "Full-time goal totals": [
        ("over15", "Over 1.5 goals", "P_OVER15", "OVER15"),
        ("under15", "Under 1.5 goals", "P_UNDER15", "UNDER15"),
        ("over25", "Over 2.5 goals", "P_OVER25", "OVER25"),
        ("under25", "Under 2.5 goals", "P_UNDER25", "UNDER25"),
        ("over35", "Over 3.5 goals", "P_OVER35", "OVER35"),
        ("under35", "Under 3.5 goals", "P_UNDER35", "UNDER35"),
    ],
    "Both teams to score": [
        ("btts_yes", "Yes", "P_BTTS", "BTTS_YES"),
        ("btts_no", "No", "P_BTTS_NO", "BTTS_NO"),
    ],
    "Half-time result": [
        ("ht_home", "Home leading at half-time", "P_HT_HOME", "HT_HOME"),
        ("ht_draw", "Level at half-time", "P_HT_DRAW", "HT_DRAW"),
        ("ht_away", "Away leading at half-time", "P_HT_AWAY", "HT_AWAY"),
    ],
    "Half-time goals": [
        ("ht_goal", "1+ first-half goals", "P_FIRST_HALF_GOAL", "HT_GOAL"),
        ("ht_no_goal", "No first-half goal", "P_NO_FIRST_HALF_GOAL", "HT_NO_GOAL"),
        ("ht_2plus", "2+ first-half goals", "P_FIRST_HALF_2PLUS", "HT_2PLUS"),
        ("ht_under15", "Under 1.5 first-half goals", "P_FIRST_HALF_UNDER15", "HT_UNDER15"),
    ],
    "Corners (8.5 line)": [
        ("corners_over85", "Over 8.5 corners", "P_OVER85_CORNERS", "CORNERS_OVER85"),
        ("corners_under85", "Under 8.5 corners", "P_UNDER85_CORNERS", "CORNERS_UNDER85"),
    ],
    "Total shots (25.5+ lines)": [
        ("shots_over255", "Over 25.5 shots", "P_OVER255_SHOTS", "SHOTS_OVER255"),
        ("shots_under255", "Under 25.5 shots", "P_UNDER255_SHOTS", "SHOTS_UNDER255"),
        ("shots_over265", "Over 26.5 shots", "P_OVER265_SHOTS", "SHOTS_OVER265"),
        ("shots_under265", "Under 26.5 shots", "P_UNDER265_SHOTS", "SHOTS_UNDER265"),
        ("shots_over275", "Over 27.5 shots", "P_OVER275_SHOTS", "SHOTS_OVER275"),
        ("shots_under275", "Under 27.5 shots", "P_UNDER275_SHOTS", "SHOTS_UNDER275"),
        ("shots_over285", "Over 28.5 shots", "P_OVER285_SHOTS", "SHOTS_OVER285"),
        ("shots_under285", "Under 28.5 shots", "P_UNDER285_SHOTS", "SHOTS_UNDER285"),
        ("shots_over295", "Over 29.5 shots", "P_OVER295_SHOTS", "SHOTS_OVER295"),
        ("shots_under295", "Under 29.5 shots", "P_UNDER295_SHOTS", "SHOTS_UNDER295"),
        ("shots_over305", "Over 30.5 shots", "P_OVER305_SHOTS", "SHOTS_OVER305"),
        ("shots_under305", "Under 30.5 shots", "P_UNDER305_SHOTS", "SHOTS_UNDER305"),
    ],
    "Shots on target (7.5 line)": [
        ("sot_over75", "Over 7.5 shots on target", "P_OVER75_SHOTS_ON_TARGET", "SOT_OVER75"),
        ("sot_under75", "Under 7.5 shots on target", "P_UNDER75_SHOTS_ON_TARGET", "SOT_UNDER75"),
    ],
    "Yellow cards (3.5 line)": [
        ("yellow_over35", "Over 3.5 yellow cards", "P_OVER35_YELLOW_CARDS", "YELLOW_OVER35"),
        ("yellow_under35", "Under 3.5 yellow cards", "P_UNDER35_YELLOW_CARDS", "YELLOW_UNDER35"),
    ],
    "Red cards": [
        ("red_yes", "At least one red card", "P_ANY_RED_CARD", "RED_YES"),
        ("red_no", "No red card", "P_NO_RED_CARD", "RED_NO"),
    ],
    "Fouls (25.5+ lines)": [
        ("fouls_over255", "Over 25.5 fouls", "P_OVER255_FOULS", "FOULS_OVER255"),
        ("fouls_under255", "Under 25.5 fouls", "P_UNDER255_FOULS", "FOULS_UNDER255"),
        ("fouls_over265", "Over 26.5 fouls", "P_OVER265_FOULS", "FOULS_OVER265"),
        ("fouls_under265", "Under 26.5 fouls", "P_UNDER265_FOULS", "FOULS_UNDER265"),
        ("fouls_over275", "Over 27.5 fouls", "P_OVER275_FOULS", "FOULS_OVER275"),
        ("fouls_under275", "Under 27.5 fouls", "P_UNDER275_FOULS", "FOULS_UNDER275"),
        ("fouls_over285", "Over 28.5 fouls", "P_OVER285_FOULS", "FOULS_OVER285"),
        ("fouls_under285", "Under 28.5 fouls", "P_UNDER285_FOULS", "FOULS_UNDER285"),
        ("fouls_over295", "Over 29.5 fouls", "P_OVER295_FOULS", "FOULS_OVER295"),
        ("fouls_under295", "Under 29.5 fouls", "P_UNDER295_FOULS", "FOULS_UNDER295"),
        ("fouls_over305", "Over 30.5 fouls", "P_OVER305_FOULS", "FOULS_OVER305"),
        ("fouls_under305", "Under 30.5 fouls", "P_UNDER305_FOULS", "FOULS_UNDER305"),
    ],
    "Offsides (2.5 line)": [
        ("offsides_over25", "Over 2.5 offsides", "P_OVER25_OFFSIDES", "OFFSIDES_OVER25"),
        ("offsides_under25", "Under 2.5 offsides", "P_UNDER25_OFFSIDES", "OFFSIDES_UNDER25"),
    ],
    "Historical shots line (21.5; results only)": [
        ("shots_over215", "Over 21.5 shots (historical line)", "P_OVER215_SHOTS", "SHOTS_OVER215"),
        ("shots_under215", "Under 21.5 shots (historical line)", "P_UNDER215_SHOTS", "SHOTS_UNDER215"),
    ],
    "Historical fouls line (21.5; results only)": [
        ("fouls_over215", "Over 21.5 fouls (historical line)", "P_OVER215_FOULS", "FOULS_OVER215"),
        ("fouls_under215", "Under 21.5 fouls (historical line)", "P_UNDER215_FOULS", "FOULS_UNDER215"),
    ],
}

HISTORICAL_ONLY_GROUPS = {
    "Historical shots line (21.5; results only)",
    "Historical fouls line (21.5; results only)",
}
ACTIVE_FEATURE_GROUPS = {
    group: markets for group, markets in FEATURE_GROUPS.items()
    if group not in HISTORICAL_ONLY_GROUPS
}
