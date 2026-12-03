"""
미국 I-94 서쪽 방향(Minneapolis–St. Paul, ATR 301) 통행량 예측 CLI 서비스.

- 날씨 입력 없이 사용자가 지정한 날짜·시각 정보만으로 시간당 통행량을 예측합니다.
- 한국 도로나 실시간 교통 정체를 예측하는 프로그램이 아닙니다.
- train_model.py가 생성한 i94_traffic_model.joblib 파일을 불러와 3가지 기능을 제공합니다:
  1) 특정 시각 통행량 예측
  2) 출발 후보 시각 비교
  3) 지정한 범위에서 목표 통행량 이하 시각 탐색
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path("i94_traffic_model.joblib")
WEEKDAY_KO = ["월", "화", "수", "목", "금", "토", "일"]


def _observed_date(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    next_first = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last_day = next_first - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def get_us_federal_holidays(year: int) -> set[date]:
    holidays_set = {
        _observed_date(date(year, 1, 1)),
        _nth_weekday_of_month(year, 1, 0, 3),
        _nth_weekday_of_month(year, 2, 0, 3),
        _last_weekday_of_month(year, 5, 0),
        _observed_date(date(year, 7, 4)),
        _nth_weekday_of_month(year, 9, 0, 1),
        _nth_weekday_of_month(year, 10, 0, 2),
        _observed_date(date(year, 11, 11)),
        _nth_weekday_of_month(year, 11, 3, 4),
        _observed_date(date(year, 12, 25)),
    }
    if year >= 2021:
        holidays_set.add(_observed_date(date(year, 6, 19)))
    return holidays_set


def is_us_federal_holiday(dt: datetime) -> int:
    d = dt.date()
    holidays_set = (
        get_us_federal_holidays(d.year - 1)
        | get_us_federal_holidays(d.year)
        | get_us_federal_holidays(d.year + 1)
    )
    return int(d in holidays_set)


def build_feature_row(dt: datetime, feature_columns: list[str]) -> pd.DataFrame:
    """단일 datetime 객체를 모델 입력 DataFrame(1행)으로 변환합니다."""
    hour = dt.hour
    dow = dt.weekday()
    month = dt.month
    row = {
        "hour": hour,
        "dayofweek": dow,
        "month": month,
        "is_weekend": int(dow >= 5),
        "is_us_federal_holiday": is_us_federal_holiday(dt),
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "dow_sin": np.sin(2 * np.pi * dow / 7.0),
        "dow_cos": np.cos(2 * np.pi * dow / 7.0),
        "month_sin": np.sin(2 * np.pi * (month - 1) / 12.0),
        "month_cos": np.cos(2 * np.pi * (month - 1) / 12.0),
    }
    return pd.DataFrame([{col: row[col] for col in feature_columns}])


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    """joblib으로 저장된 학습 모델 번들을 불러옵니다."""
    if not model_path.exists():
        print(
            f"[오류] 모델 파일({model_path})을 찾을 수 없습니다.\n"
            "먼저 `python train_model.py`를 실행해 모델을 학습·저장하세요.",
            file=sys.stderr,
        )
        sys.exit(1)
    return joblib.load(model_path)


def classify_volume(volume: float, quantiles: dict[str, float]) -> str:
    """학습 데이터의 분위수를 기준으로 통행량 수준을 분류합니다."""
    if volume <= quantiles["q25"]:
        return "여유"
    if volume <= quantiles["q50"]:
        return "보통"
    if volume <= quantiles["q75"]:
        return "다소 혼잡"
    return "혼잡"


def predict_volume(bundle: dict[str, Any], dt: datetime) -> float:
    """특정 시각의 예측 통행량(대/시간)을 반환합니다."""
    X_row = build_feature_row(dt, bundle["feature_columns"])
    pred = float(bundle["model"].predict(X_row)[0])
    return max(0.0, pred)


# ---------------------------------------------------------------------------
# 세부 기능 1: 특정 시각 통행량 예측
# ---------------------------------------------------------------------------
def feature_predict_single(bundle: dict[str, Any], dt: datetime) -> dict[str, Any]:
    pred = predict_volume(bundle, dt)
    level = classify_volume(pred, bundle["quantiles"])
    holiday_flag = bool(is_us_federal_holiday(dt))
    return {
        "datetime": dt,
        "weekday": WEEKDAY_KO[dt.weekday()],
        "is_holiday": holiday_flag,
        "predicted_volume": pred,
        "level": level,
    }


def print_single_prediction(res: dict[str, Any]) -> None:
    dt = res["datetime"]
    hol_text = "미국 연방 공휴일" if res["is_holiday"] else "일반일"
    print("\n[기능 1] 특정 시각 통행량 예측 결과")
    print(f"- 입력 시각   : {dt:%Y-%m-%d %H:%M} ({res['weekday']}요일, {hol_text})")
    print(f"- 예측 통행량 : 시간당 약 {res['predicted_volume']:,.0f}대")
    print(f"- 혼잡 수준   : {res['level']}")


# ---------------------------------------------------------------------------
# 세부 기능 2: 출발 후보 시각 비교
# ---------------------------------------------------------------------------
def feature_compare_candidates(
    bundle: dict[str, Any], datetimes: list[datetime]
) -> list[dict[str, Any]]:
    rows = [feature_predict_single(bundle, dt) for dt in datetimes]
    rows.sort(key=lambda r: r["predicted_volume"])
    return rows


def print_comparison(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("비교할 후보 시각이 없습니다.")
        return
    best = rows[0]
    worst = rows[-1]
    print("\n[기능 2] 출발 후보 시각 비교 (예측 통행량 적은 순)")
    print(f"{'순위':>4} | {'출발 후보 시각':<19} | {'요일':^4} | {'공휴일':^6} | {'예측 통행량':>12} | {'수준'}")
    print("-" * 74)
    for idx, r in enumerate(rows, start=1):
        hol = "예" if r["is_holiday"] else "아니오"
        print(
            f"{idx:>4} | {r['datetime']:%Y-%m-%d %H:%M}     | "
            f"{r['weekday']:^4} | {hol:^6} | "
            f"{r['predicted_volume']:>9,.0f}대/시 | {r['level']}"
        )
    diff = worst["predicted_volume"] - best["predicted_volume"]
    print(
        f"\n-> 추천 출발 시각: {best['datetime']:%Y-%m-%d %H:%M} "
        f"(최대 혼잡 후보 대비 시간당 약 {diff:,.0f}대 적음)"
    )


# ---------------------------------------------------------------------------
# 세부 기능 3: 지정한 범위에서 목표 통행량 이하 시각 탐색
# ---------------------------------------------------------------------------
def feature_find_target_window(
    bundle: dict[str, Any],
    target_date: date,
    start_hour: int,
    end_hour: int,
    max_volume: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if start_hour > end_hour:
        raise ValueError("시작 시각은 종료 시각보다 빠르거나 같아야 합니다.")
    all_slots: list[dict[str, Any]] = []
    for h in range(start_hour, end_hour + 1):
        dt = datetime(target_date.year, target_date.month, target_date.day, h, 0)
        all_slots.append(feature_predict_single(bundle, dt))
    matched = [s for s in all_slots if s["predicted_volume"] <= max_volume]
    return matched, all_slots


def print_target_window(
    matched: list[dict[str, Any]],
    all_slots: list[dict[str, Any]],
    max_volume: float,
) -> None:
    print(f"\n[기능 3] 목표 통행량(시간당 {max_volume:,.0f}대 이하) 시각 탐색 결과")
    if not matched:
        best_slot = min(all_slots, key=lambda s: s["predicted_volume"])
        print("지정한 시간 범위 내 목표 통행량 이하인 시각이 없습니다.")
        print(
            f"-> 범위 내 최소 통행량 시각: {best_slot['datetime']:%Y-%m-%d %H:%M} "
            f"(시간당 약 {best_slot['predicted_volume']:,.0f}대)"
        )
        return

    print(f"총 {len(matched)}개 시간대가 조건을 충족합니다:")
    for s in matched:
        print(
            f"- {s['datetime']:%Y-%m-%d %H:%M} ({s['weekday']}요일): "
            f"시간당 약 {s['predicted_volume']:,.0f}대 [{s['level']}]"
        )
    best_slot = min(matched, key=lambda s: s["predicted_volume"])
    print(
        f"\n-> 가장 한산한 추천 시각: {best_slot['datetime']:%Y-%m-%d %H:%M} "
        f"(시간당 약 {best_slot['predicted_volume']:,.0f}대)"
    )


def print_model_info(bundle: dict[str, Any]) -> None:
    info = bundle["dataset_info"]
    metrics = bundle["metrics"]
    print("\n[모델 및 데이터 정보]")
    print(f"- 대상 구간 : {info['location']}")
    print(f"- 데이터셋  : {info['source_url']}")
    print(f"- 사용 모델 : {bundle['model_name']}")
    print(
        f"- 테스트 성능 (최신 20% 홀드아웃): "
        f"R2={metrics['test_r2']:.4f}, MAE={metrics['test_mae']:.1f}대/시, RMSE={metrics['test_rmse']:.1f}대/시"
    )


def _prompt_datetime(prompt_text: str) -> datetime:
    while True:
        raw = input(prompt_text).strip()
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H"):
            try:
                return datetime.strptime(raw, fmt)
            except ValueError:
                continue
        print("형식이 올바르지 않습니다. 예: 2026-12-05 08:00")


def _prompt_date(prompt_text: str) -> date:
    while True:
        raw = input(prompt_text).strip()
        try:
            return datetime.strptime(raw, "%Y-%m-%d").date()
        except ValueError:
            print("형식이 올바르지 않습니다. 예: 2026-12-05")


def run_interactive_menu(bundle: dict[str, Any]) -> None:
    print("=" * 72)
    print("미국 I-94 서쪽 방향 고속도로 통행량 예측 CLI (날씨 입력 불필요)")
    print("대상: Minneapolis–St. Paul I-94 ATR 301 | 주의: 한국 도로·실시간 정체 아님")
    print("=" * 72)

    while True:
        print("\n메뉴를 선택하세요:")
        print("  1. 특정 시각 통행량 예측")
        print("  2. 출발 후보 시각 비교")
        print("  3. 지정한 범위에서 목표 통행량 이하 시각 탐색")
        print("  4. 모델 정보 및 성능 지표 확인")
        print("  0. 종료")
        choice = input("선택 (0-4): ").strip()

        if choice == "1":
            dt = _prompt_datetime("예측할 날짜·시각 (YYYY-MM-DD HH:MM): ")
            print_single_prediction(feature_predict_single(bundle, dt))

        elif choice == "2":
            base_date = _prompt_date("출발 날짜 (YYYY-MM-DD): ")
            times_raw = input("후보 시각들 (쉼표로 구분, 예: 07:00, 08:30, 10:00, 14:00): ")
            candidates: list[datetime] = []
            for token in times_raw.split(","):
                token = token.strip()
                if not token:
                    continue
                try:
                    t = datetime.strptime(token, "%H:%M").time()
                except ValueError:
                    t = datetime.strptime(token, "%H").time()
                candidates.append(datetime.combine(base_date, t))
            print_comparison(feature_compare_candidates(bundle, candidates))

        elif choice == "3":
            target_date = _prompt_date("탐색할 날짜 (YYYY-MM-DD): ")
            start_h = int(input("시작 시 (0-23, 예: 6): ").strip())
            end_h = int(input("종료 시 (0-23, 예: 22): ").strip())
            max_vol = float(input("목표 최대 통행량 (대/시간, 예: 3000): ").strip())
            matched, all_slots = feature_find_target_window(
                bundle, target_date, start_h, end_h, max_vol
            )
            print_target_window(matched, all_slots, max_vol)

        elif choice == "4":
            print_model_info(bundle)

        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("0에서 4 사이의 번호를 입력해주세요.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="미국 I-94 서쪽 방향 고속도로 통행량 예측 CLI"
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="불러올 joblib 모델 경로 (기본: i94_traffic_model.joblib)",
    )
    sub = parser.add_subparsers(dest="command")

    p1 = sub.add_parser("predict", help="기능 1: 특정 시각 통행량 예측")
    p1.add_argument("--datetime", required=True, help="예측 시각 (YYYY-MM-DD HH:MM)")

    p2 = sub.add_parser("compare", help="기능 2: 출발 후보 시각 비교")
    p2.add_argument("--date", required=True, help="출발 날짜 (YYYY-MM-DD)")
    p2.add_argument(
        "--times", nargs="+", required=True, help="후보 시각 목록 (예: 07:00 09:00 14:00)"
    )

    p3 = sub.add_parser("find", help="기능 3: 지정 범위에서 목표 통행량 이하 시각 탐색")
    p3.add_argument("--date", required=True, help="탐색 날짜 (YYYY-MM-DD)")
    p3.add_argument("--start-hour", type=int, default=6, help="시작 시 (0-23)")
    p3.add_argument("--end-hour", type=int, default=22, help="종료 시 (0-23)")
    p3.add_argument("--target", type=float, required=True, help="목표 최대 통행량(대/시간)")

    sub.add_parser("info", help="모델 정보 및 성능 지표 확인")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    bundle = load_model_bundle(args.model_path)

    if args.command is None:
        run_interactive_menu(bundle)
    elif args.command == "predict":
        dt = datetime.strptime(args.datetime, "%Y-%m-%d %H:%M")
        print_single_prediction(feature_predict_single(bundle, dt))
    elif args.command == "compare":
        d = datetime.strptime(args.date, "%Y-%m-%d").date()
        candidates = [
            datetime.combine(d, datetime.strptime(t, "%H:%M").time())
            for t in args.times
        ]
        print_comparison(feature_compare_candidates(bundle, candidates))
    elif args.command == "find":
        d = datetime.strptime(args.date, "%Y-%m-%d").date()
        matched, all_slots = feature_find_target_window(
            bundle, d, args.start_hour, args.end_hour, args.target
        )
        print_target_window(matched, all_slots, args.target)
    elif args.command == "info":
        print_model_info(bundle)


if __name__ == "__main__":
    main()