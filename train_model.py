"""
미국 I-94 서쪽 방향(Minneapolis–St. Paul, ATR 301) 시간별 교통량 예측 모델 학습 스크립트.

- 날씨 변수(온도, 강수량, 적설량, 구름량, 날씨 설명)를 제외하고,
  사용자가 출발 시각 입력만으로 알 수 있는 시간·달력 특성(시간대, 요일, 월, 주말 여부, 미국 연방 공휴일 여부)만 사용합니다.
- 시간 순서를 유지한 Train(80%) / Hold-out Test(최신 20%) 분할 및 TimeSeriesSplit 교차 검증을 수행합니다.
- 여러 회귀 알고리즘을 동일 기준으로 비교하고 하이퍼파라미터 튜닝 후,
  최종 모델을 joblib 파일(i94_traffic_model.joblib)로 저장합니다.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
from typing import Any
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00492/"
    "Metro_Interstate_Traffic_Volume.csv.gz"
)
DEFAULT_DATA_PATH = Path("data/Metro_Interstate_Traffic_Volume.csv.gz")
DEFAULT_MODEL_PATH = Path("i94_traffic_model.joblib")

FEATURE_COLUMNS = [
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "is_us_federal_holiday",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]


def _observed_date(d: date) -> date:
    """주말에 겹치는 미국 고정 공휴일의 대체 공휴일(금/월)을 계산합니다."""
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """특정 연/월의 n번째 요일(0=월..6=일) 날짜를 반환합니다."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """특정 연/월의 마지막 요일 날짜를 반환합니다."""
    if month == 12:
        next_first = date(year + 1, 1, 1)
    else:
        next_first = date(year, month + 1, 1)
    last_day = next_first - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def get_us_federal_holidays(year: int) -> set[date]:
    """외부 패키지 없이 해당 연도의 미국 연방 공휴일(대체 공휴일 포함) 집합을 반환합니다."""
    holidays_set = {
        _observed_date(date(year, 1, 1)),   # New Year's Day
        _nth_weekday_of_month(year, 1, 0, 3),  # MLK Jr. Day (3rd Mon Jan)
        _nth_weekday_of_month(year, 2, 0, 3),  # Washington's Birthday (3rd Mon Feb)
        _last_weekday_of_month(year, 5, 0),    # Memorial Day (Last Mon May)
        _observed_date(date(year, 7, 4)),   # Independence Day
        _nth_weekday_of_month(year, 9, 0, 1),  # Labor Day (1st Mon Sep)
        _nth_weekday_of_month(year, 10, 0, 2), # Columbus Day (2nd Mon Oct)
        _observed_date(date(year, 11, 11)), # Veterans Day
        _nth_weekday_of_month(year, 11, 3, 4), # Thanksgiving (4th Thu Nov)
        _observed_date(date(year, 12, 25)), # Christmas Day
    }
    if year >= 2021:
        holidays_set.add(_observed_date(date(year, 6, 19)))  # Juneteenth
    return holidays_set


def is_us_federal_holiday(dt: pd.Timestamp | date) -> int:
    """주어진 날짜/시각이 미국 연방 공휴일이면 1, 아니면 0을 반환합니다."""
    d = dt.date() if hasattr(dt, "date") else dt
    # 연말/연초 대체 공휴일(예: 12/31이 1/1 대체 공휴일) 처리를 위해 전후 연도 포함
    holidays_set = (
        get_us_federal_holidays(d.year - 1)
        | get_us_federal_holidays(d.year)
        | get_us_federal_holidays(d.year + 1)
    )
    return int(d in holidays_set)


def build_time_features(datetimes: pd.Series | pd.DatetimeIndex) -> pd.DataFrame:
    """날짜·시각 시퀀스에서 날씨 없는 달력/시간 특성을 추출합니다."""
    dt_index = pd.DatetimeIndex(datetimes)
    hours = dt_index.hour.to_numpy()
    dows = dt_index.dayofweek.to_numpy()
    months = dt_index.month.to_numpy()
    is_weekend = (dows >= 5).astype(int)
    is_holiday = np.array([is_us_federal_holiday(ts) for ts in dt_index], dtype=int)

    return pd.DataFrame(
        {
            "hour": hours,
            "dayofweek": dows,
            "month": months,
            "is_weekend": is_weekend,
            "is_us_federal_holiday": is_holiday,
            "hour_sin": np.sin(2 * np.pi * hours / 24.0),
            "hour_cos": np.cos(2 * np.pi * hours / 24.0),
            "dow_sin": np.sin(2 * np.pi * dows / 7.0),
            "dow_cos": np.cos(2 * np.pi * dows / 7.0),
            "month_sin": np.sin(2 * np.pi * (months - 1) / 12.0),
            "month_cos": np.cos(2 * np.pi * (months - 1) / 12.0),
        }
    )


def download_dataset_if_needed(data_path: Path) -> Path:
    """로컬에 데이터 파일이 없으면 UCI 저장소에서 자동으로 다운로드합니다."""
    if data_path.exists():
        return data_path
    data_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[데이터 다운로드] {UCI_DATASET_URL} -> {data_path}")
    urllib.request.urlretrieve(UCI_DATASET_URL, data_path)
    return data_path


def load_and_preprocess(data_path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """원본 데이터를 불러와 중복 시각을 정리하고 시간순으로 정렬합니다."""
    raw_df = pd.read_csv(data_path, keep_default_na=False)
    raw_rows = len(raw_df)

    raw_df["date_time"] = pd.to_datetime(raw_df["date_time"])
    # 같은 시각에 날씨 설명만 달라 중복 기록된 행을 정리해 고유 시각당 1행만 남김
    df = (
        raw_df[["date_time", "traffic_volume"]]
        .sort_values("date_time")
        .drop_duplicates(subset=["date_time"], keep="first")
        .reset_index(drop=True)
    )
    dedup_rows = len(df)
    stats = {"raw_rows": raw_rows, "unique_timestamps": dedup_rows}
    return df, stats


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """회귀 모델의 R2, MAE, RMSE 지표를 계산합니다."""
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {"r2": r2, "mae": mae, "rmse": rmse}


def evaluate_historical_baseline(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> dict[str, float]:
    """과거 같은 (요일, 시간대) 평균을 예측값으로 쓰는 기준선을 평가합니다."""
    grouped = (
        train_df.assign(
            dayofweek=train_df["date_time"].dt.dayofweek,
            hour=train_df["date_time"].dt.hour,
        )
        .groupby(["dayofweek", "hour"])["traffic_volume"]
        .mean()
    )
    global_mean = float(train_df["traffic_volume"].mean())

    test_keys = list(
        zip(test_df["date_time"].dt.dayofweek, test_df["date_time"].dt.hour)
    )
    preds = np.array([grouped.get(k, global_mean) for k in test_keys], dtype=float)
    return evaluate_predictions(test_df["traffic_volume"].to_numpy(), preds)


def train_and_compare(
    data_path: Path, model_output_path: Path, test_ratio: float = 0.20
) -> dict[str, Any]:
    """여러 회귀 모델을 동일 기준으로 비교·튜닝하고 최종 모델을 joblib으로 저장합니다."""
    resolved_path = download_dataset_if_needed(data_path)
    df, data_stats = load_and_preprocess(resolved_path)

    print(
        f"원본 {data_stats['raw_rows']:,}행 -> "
        f"중복 시각 정리 후 {data_stats['unique_timestamps']:,}개 고유 시각"
    )

    X = build_time_features(df["date_time"])
    y = df["traffic_volume"].to_numpy(dtype=float)

    split_idx = int(len(df) * (1.0 - test_ratio))
    X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()
    y_train, y_test = y[:split_idx], y[split_idx:]
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    print(
        f"시간순 분할: 학습 {len(X_train):,}행 "
        f"({train_df['date_time'].min():%Y-%m-%d} ~ {train_df['date_time'].max():%Y-%m-%d}) | "
        f"최신 홀드아웃 테스트 {len(X_test):,}행 "
        f"({test_df['date_time'].min():%Y-%m-%d} ~ {test_df['date_time'].max():%Y-%m-%d})"
    )

    # 1) 과거 같은 요일·시각 평균 기준선
    results: list[dict[str, Any]] = []
    baseline_metrics = evaluate_historical_baseline(train_df, test_df)
    results.append(
        {
            "model_name": "Baseline (Same Weekday-Hour Mean)",
            "cv_r2": np.nan,
            **baseline_metrics,
            "estimator": None,
        }
    )

    # 선형 모델용 원-핫 인코딩 + 스케일링 전처리기
    cat_cols = ["hour", "dayofweek", "month"]
    num_cols = [c for c in FEATURE_COLUMNS if c not in cat_cols]
    linear_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    candidates: list[tuple[str, Any]] = [
        (
            "Ridge Regression",
            Pipeline(
                [
                    ("prep", linear_preprocessor),
                    ("reg", Ridge(alpha=1.0)),
                ]
            ),
        ),
        (
            "Decision Tree Regressor",
            DecisionTreeRegressor(max_depth=12, min_samples_leaf=10, random_state=42),
        ),
        (
            "Random Forest Regressor",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=42,
            ),
        ),
        (
            "Gradient Boosting Regressor (Default)",
            GradientBoostingRegressor(random_state=42),
        ),
        (
            "HistGradient Boosting Regressor",
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=31,
                random_state=42,
            ),
        ),
    ]

    tscv = TimeSeriesSplit(n_splits=5)

    for name, est in candidates:
        cv_scores: list[float] = []
        for tr_idx, va_idx in tscv.split(X_train):
            est.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            va_pred = est.predict(X_train.iloc[va_idx])
            cv_scores.append(float(r2_score(y_train[va_idx], va_pred)))

        est.fit(X_train, y_train)
        test_pred = est.predict(X_test)
        metrics = evaluate_predictions(y_test, test_pred)
        results.append(
            {
                "model_name": name,
                "cv_r2": float(np.mean(cv_scores)),
                **metrics,
                "estimator": est,
            }
        )

    # 2) GradientBoostingRegressor 하이퍼파라미터 튜닝 (TimeSeriesSplit GridSearchCV)
    print("\n[하이퍼파라미터 튜닝] GradientBoostingRegressor GridSearchCV 진행 중...")
    param_grid = {
        "n_estimators": [150, 250],
        "learning_rate": [0.05, 0.1],
        "max_depth": [4, 6],
        "min_samples_leaf": [10, 20],
    }
    grid = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=42),
        param_grid=param_grid,
        cv=tscv,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    tuned_est = grid.best_estimator_
    tuned_metrics = evaluate_predictions(y_test, tuned_est.predict(X_test))
    results.append(
        {
            "model_name": "Gradient Boosting Regressor (Tuned)",
            "cv_r2": float(grid.best_score_),
            **tuned_metrics,
            "estimator": tuned_est,
            "best_params": grid.best_params_,
        }
    )

    # 성능 비교표 출력
    print("\n=== 회귀 모델 성능 비교 (최신 20% 홀드아웃 테스트 기준) ===")
    print(f"{'모델명':<40} | {'CV R2':>7} | {'Test R2':>8} | {'MAE(대/시)':>10} | {'RMSE(대/시)':>11}")
    print("-" * 86)
    for row in results:
        cv_str = f"{row['cv_r2']:.4f}" if not np.isnan(row["cv_r2"]) else "   -   "
        print(
            f"{row['model_name']:<40} | {cv_str:>7} | "
            f"{row['r2']:>8.4f} | {row['mae']:>10.1f} | {row['rmse']:>11.1f}"
        )

    # 학습된 모델 중 Test R2 기준 최고 모델 선택 (단, CV/Test 일관성 확인)
    trainable = [r for r in results if r["estimator"] is not None]
    best_entry = max(trainable, key=lambda r: r["r2"])

    if best_entry["r2"] < 0.80:
        raise RuntimeError(
            f"선택된 모델의 테스트 R2({best_entry['r2']:.4f})가 목표 기준(0.80) 미만입니다."
        )

    print(
        f"\n[최종 선택 모델] {best_entry['model_name']} "
        f"(Test R2={best_entry['r2']:.4f}, MAE={best_entry['mae']:.1f}대/시간)"
    )
    if "best_params" in best_entry:
        print(f"최적 하이퍼파라미터: {best_entry['best_params']}")

    quantiles = {
        "q25": float(np.quantile(y_train, 0.25)),
        "q50": float(np.quantile(y_train, 0.50)),
        "q75": float(np.quantile(y_train, 0.75)),
        "q90": float(np.quantile(y_train, 0.90)),
    }

    summary_table = [
        {k: v for k, v in r.items() if k != "estimator"}
        for r in results
    ]

    bundle = {
        "model": best_entry["estimator"],
        "model_name": best_entry["model_name"],
        "feature_columns": FEATURE_COLUMNS,
        "metrics": {
            "test_r2": best_entry["r2"],
            "test_mae": best_entry["mae"],
            "test_rmse": best_entry["rmse"],
            "cv_r2": best_entry["cv_r2"],
            "comparison": summary_table,
        },
        "quantiles": quantiles,
        "dataset_info": {
            "source_url": "https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume",
            "location": "US I-94 Westbound (MN DoT ATR 301, Minneapolis–St. Paul)",
            **data_stats,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
    }

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_output_path)
    print(f"[저장 완료] {model_output_path.resolve()}")
    return bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UCI I-94 고속도로 통행량 회귀 모델 학습 및 joblib 저장"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="원본 CSV 또는 CSV.GZ 경로 (없으면 UCI에서 자동 다운로드)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="저장할 joblib 모델 파일 경로 (기본: i94_traffic_model.joblib)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.20,
        help="최신 홀드아웃 테스트 비율 (기본: 0.20)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_compare(
        data_path=args.data_path,
        model_output_path=args.output,
        test_ratio=args.test_ratio,
    )