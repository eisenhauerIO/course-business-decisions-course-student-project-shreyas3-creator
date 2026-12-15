import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

RANDOM_STATE = 42

def extract_route_features(route):

    # Sort observations chronologically
    route = route.sort_values("elapsed_time")

    # Identify candidate route break observations
    valid_frames = route[
        (route["s"] >= 3) &
        (route["elapsed_time"] >= 0.5) &
        (route["elapsed_time"] <=
         route["elapsed_time"].max() - 0.5)
    ].dropna(subset=["smoothed_turning_rate"])

    if valid_frames.empty:
        return None

    # Detect the candidate route break
    break_index = valid_frames[
        "smoothed_turning_rate"
    ].idxmax()

    break_time = route.loc[
        break_index, "elapsed_time"
    ]

    # Require complete measurement windows
    if (
        break_time - 1.5 < route["elapsed_time"].min()
        or break_time + 1.5 > route["elapsed_time"].max()
    ):
        return None

    # Define movement phases
    approach = route[
        route["elapsed_time"].between(
            break_time - 1.5, break_time - 0.5
        )
    ]

    during_break = route[
        route["elapsed_time"].between(
            break_time - 0.5, break_time + 0.5
        )
    ]

    recovery = route[
        route["elapsed_time"].between(
            break_time + 0.5, break_time + 1.5
        )
    ]

    # Ensure sufficient observations
    if min(len(approach), len(during_break),
           len(recovery)) < 10:
        return None

    # Calculate speed retention
    approach_speed = approach["s"].max()
    minimum_break_speed = during_break["s"].min()

    if approach_speed <= 0:
        return None

    speed_retention = (
        minimum_break_speed / approach_speed
    ) * 100

    # Calculate braking and reacceleration
    braking_rate = max(
        0, -during_break["signed_acceleration"].min()
    )

    reacceleration_rate = max(
        0, recovery["signed_acceleration"].max()
    )

    peak_turning_rate = (
        during_break["smoothed_turning_rate"].max()
    )

    # Calculate speed recovery time
    minimum_index = during_break["s"].idxmin()

    minimum_time = route.loc[
        minimum_index, "elapsed_time"
    ]

    recovered = route[
        (route["elapsed_time"] > minimum_time) &
        (route["elapsed_time"] <= break_time + 1.5) &
        (route["s"] >= approach_speed)
    ]

    recovery_time = (
        recovered["elapsed_time"].iloc[0] - minimum_time
        if not recovered.empty else np.nan
    )

    # Return calculated features
    return {
        "nfl_id": route["nfl_id"].iloc[0],
        "draft_year": route["draft_year"].iloc[0],
        "event_id": route["event_id"].iloc[0],
        "attempt": route["attempt"].iloc[0],
        "drill_name": route["drill_name"].iloc[0],
        "break_time": break_time,
        "approach_speed": approach_speed,
        "minimum_break_speed": minimum_break_speed,
        "speed_retention": speed_retention,
        "braking_rate": braking_rate,
        "reacceleration_rate": reacceleration_rate,
        "peak_turning_rate": peak_turning_rate,
        "recovery_time": recovery_time,
        "recovered_within_window": int(
            not recovered.empty
        )
    }

def create_model_pipeline(algorithm):

    # Ordinary Least Squares regression
    if algorithm == "OLS":

        return Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                LinearRegression()
            )
        ])

    # Ridge regression
    elif algorithm == "Ridge":

        return Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            ),
            (
                "model",
                Ridge()
            )
        ])

    # Random Forest regression
    elif algorithm == "Random Forest":

        return Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )
        ])

    else:
        raise ValueError(
            f"Unknown algorithm: {algorithm}"
        )

def create_baseline_model():

    return DummyRegressor(
        strategy="mean"
    )
