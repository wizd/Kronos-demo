import argparse
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from binance.client import Client

from model import KronosTokenizer, Kronos, KronosPredictor


def load_model(model_cache_dir: Path, desired_device: str = "auto", model_variant: str = "small"):
    print("Loading Kronos model...")
    # Map model variant to HF repo ids and context length
    variant = (model_variant or "small").lower()
    variant_map = {
        "mini": {
            "model_id": "NeoQuasar/Kronos-mini",
            "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-2k",
            "max_context": 2048,
        },
        "small": {
            "model_id": "NeoQuasar/Kronos-Small",  # keep accepted casing
            "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
            "max_context": 512,
        },
        "base": {
            "model_id": "NeoQuasar/Kronos-base",
            "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
            "max_context": 512,
        },
    }
    if variant not in variant_map:
        raise ValueError(f"Unsupported model variant: {model_variant}")

    cfg = variant_map[variant]
    tokenizer = KronosTokenizer.from_pretrained(cfg["tokenizer_id"], cache_dir=str(model_cache_dir))
    model = Kronos.from_pretrained(cfg["model_id"], cache_dir=str(model_cache_dir))
    tokenizer.eval()
    model.eval()
    # Resolve device per user preference
    desired_device = (desired_device or "auto").lower()
    if desired_device == "cpu":
        device = "cpu"
    elif desired_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA but no CUDA device is available.")
        device = "cuda"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    predictor = KronosPredictor(model, tokenizer, device=device, max_context=cfg["max_context"]) 
    if device == "cuda":
        try:
            gpu_name = torch.cuda.get_device_name(0)
            print(f"Model loaded successfully. Using device: {device} ({gpu_name}) | variant: {variant} | context: {cfg['max_context']}")
        except Exception:
            print(f"Model loaded successfully. Using device: {device} | variant: {variant} | context: {cfg['max_context']}")
    else:
        print(f"Model loaded successfully. Using device: {device} | variant: {variant} | context: {cfg['max_context']}")
    return predictor, variant


def fetch_binance_data(symbol: str, interval: str, hist_points: int, vol_window: int) -> pd.DataFrame:
    limit = hist_points + vol_window
    print(f"Fetching {limit} bars of {symbol} {interval} data from Binance...")
    client = Client()
    klines = client.get_klines(symbol=symbol, interval=interval, limit=limit)

    cols = [
        'open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
        'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume',
        'taker_buy_quote_asset_volume', 'ignore'
    ]
    df = pd.DataFrame(klines, columns=cols)
    df = df[['open_time', 'open', 'high', 'low', 'close', 'volume', 'quote_asset_volume']]
    df.rename(columns={'quote_asset_volume': 'amount', 'open_time': 'timestamps'}, inplace=True)

    df['timestamps'] = pd.to_datetime(df['timestamps'], unit='ms')
    for col in ['open', 'high', 'low', 'close', 'volume', 'amount']:
        df[col] = pd.to_numeric(df[col])

    print("Data fetched successfully.")
    return df


def make_predictions(df: pd.DataFrame, predictor: KronosPredictor, pred_horizon: int, sample_count: int):
    last_timestamp = df['timestamps'].max()
    start_new_range = last_timestamp + pd.Timedelta(hours=1)
    new_timestamps_index = pd.date_range(start=start_new_range, periods=pred_horizon, freq='H')
    y_timestamp = pd.Series(new_timestamps_index, name='y_timestamp')
    x_timestamp = df['timestamps']
    x_df = df[['open', 'high', 'low', 'close', 'volume', 'amount']]

    print("Making main prediction (T=0.6)...")
    begin_time = time.time()
    close_preds_main, volume_preds_main = predictor.predict(
        df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
        pred_len=pred_horizon, T=0.6, top_p=0.9, sample_count=sample_count, verbose=True
    )
    print(f"Main prediction completed in {time.time() - begin_time:.2f} seconds.")

    print("Making volatility prediction (T=0.9)...")
    begin_time = time.time()
    close_preds_volatility, _ = predictor.predict(
        df=x_df, x_timestamp=x_timestamp, y_timestamp=y_timestamp,
        pred_len=pred_horizon, T=0.9, top_p=0.9, sample_count=sample_count, verbose=True
    )
    print(f"Volatility prediction completed in {time.time() - begin_time:.2f} seconds.")

    return close_preds_main, volume_preds_main, close_preds_volatility


def calculate_metrics(hist_df: pd.DataFrame, close_preds_df: pd.DataFrame, v_close_preds_df: pd.DataFrame, vol_window: int):
    last_close = hist_df['close'].iloc[-1]

    final_hour_preds = close_preds_df.iloc[-1]
    upside_prob = (final_hour_preds > last_close).mean()

    hist_log_returns = np.log(hist_df['close'] / hist_df['close'].shift(1))
    historical_vol = hist_log_returns.iloc[-vol_window:].std()

    amplification_count = 0
    for col in v_close_preds_df.columns:
        full_sequence = pd.concat([pd.Series([last_close]), v_close_preds_df[col]]).reset_index(drop=True)
        pred_log_returns = np.log(full_sequence / full_sequence.shift(1))
        predicted_vol = pred_log_returns.std()
        if predicted_vol > historical_vol:
            amplification_count += 1

    vol_amp_prob = amplification_count / len(v_close_preds_df.columns)
    return upside_prob, vol_amp_prob


def create_plot(symbol: str, pred_horizon: int, hist_df: pd.DataFrame, close_preds_df: pd.DataFrame, volume_preds_df: pd.DataFrame, output_path: Path):
    print("Generating forecast chart...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

    hist_time = hist_df['timestamps']
    last_hist_time = hist_time.iloc[-1]
    pred_time = pd.to_datetime([last_hist_time + timedelta(hours=i + 1) for i in range(len(close_preds_df))])

    ax1.plot(hist_time, hist_df['close'], color='royalblue', label='Historical Price', linewidth=1.5)
    mean_preds = close_preds_df.mean(axis=1)
    ax1.plot(pred_time, mean_preds, color='darkorange', linestyle='-', label='Mean Forecast')
    ax1.fill_between(pred_time, close_preds_df.min(axis=1), close_preds_df.max(axis=1), color='darkorange', alpha=0.2, label='Forecast Range (Min-Max)')
    ax1.set_title(f'{symbol} Probabilistic Price & Volume Forecast (Next {pred_horizon} Hours)', fontsize=16, weight='bold')
    ax1.set_ylabel('Price (USDT)')
    ax1.legend()
    ax1.grid(True, which='both', linestyle='--', linewidth=0.5)

    ax2.bar(hist_time, hist_df['volume'], color='skyblue', label='Historical Volume', width=0.03)
    ax2.bar(pred_time, volume_preds_df.mean(axis=1), color='sandybrown', label='Mean Forecasted Volume', width=0.03)
    ax2.set_ylabel('Volume')
    ax2.set_xlabel('Time (UTC)')
    ax2.legend()
    ax2.grid(True, which='both', linestyle='--', linewidth=0.5)

    separator_time = hist_time.iloc[-1] + timedelta(minutes=30)
    for ax in [ax1, ax2]:
        ax.axvline(x=separator_time, color='red', linestyle='--', linewidth=1.5, label='_nolegend_')
        ax.tick_params(axis='x', rotation=30)

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"Chart saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate a one-off Kronos forecast for a given symbol and output image+JSON.")
    parser.add_argument('--symbol', type=str, required=True, help='Trading pair symbol, e.g., UNIUSDT')
    parser.add_argument('--interval', type=str, default='1h', help='Kline interval, e.g., 1h')
    parser.add_argument('--hist-points', type=int, default=360, help='Number of historical points for the chart context')
    parser.add_argument('--pred-horizon', type=int, default=24, help='Prediction horizon in hours')
    parser.add_argument('--samples', type=int, default=30, help='Monte Carlo sample paths')
    parser.add_argument('--vol-window', type=int, default=24, help='Window (hours) for historical volatility baseline')
    parser.add_argument('--outdir', type=str, default='outputs', help='Directory to save outputs')
    parser.add_argument('--model-cache', type=str, default='../Kronos_model', help='Model cache directory')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'], help='Select device to run inference')
    parser.add_argument('--model', type=str, default='small', choices=['mini', 'small', 'base'], help='Select model size (default: small)')

    args = parser.parse_args()

    repo_path = Path(__file__).parent.resolve()
    out_dir = (repo_path / args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_cache_dir = (repo_path / args.model_cache).resolve()
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    predictor, variant = load_model(model_cache_dir, desired_device=args.device, model_variant=args.model)

    df_full = fetch_binance_data(args.symbol, args.interval, args.hist_points, args.vol_window)
    df_for_model = df_full.iloc[:-1]

    close_preds, volume_preds, v_close_preds = make_predictions(
        df_for_model, predictor, args.pred_horizon, args.samples
    )

    hist_df_for_plot = df_for_model.tail(args.hist_points)
    hist_df_for_metrics = df_for_model.tail(args.vol_window)

    upside_prob, vol_amp_prob = calculate_metrics(
        hist_df_for_metrics, close_preds, v_close_preds, args.vol_window
    )

    image_path = out_dir / f"{args.symbol}_forecast.png"
    create_plot(args.symbol, args.pred_horizon, hist_df_for_plot, close_preds, volume_preds, image_path)

    last_close = hist_df_for_plot['close'].iloc[-1]
    end_mean = float(close_preds.iloc[-1].mean())
    end_min = float(close_preds.iloc[-1].min())
    end_max = float(close_preds.iloc[-1].max())
    end_change_pct = (end_mean - float(last_close)) / float(last_close)

    now_utc = datetime.now(timezone.utc)

    summary_cn = (
        f"{args.symbol} 未来{args.pred_horizon}小时上涨概率为 {upside_prob:.1%}，"
        f"波动放大概率为 {vol_amp_prob:.1%}。"
        f"末端均值价约为 {end_mean:.4f}（区间 {end_min:.4f} ~ {end_max:.4f}），"
        f"相对最新价变动 {end_change_pct:+.2%}。"
    )

    result = {
        "symbol": args.symbol,
        "interval": args.interval,
        "hist_points": args.hist_points,
        "pred_horizon_hours": args.pred_horizon,
        "samples": args.samples,
        "generated_at_utc": now_utc.strftime('%Y-%m-%d %H:%M:%S'),
        "model": variant,
        "metrics": {
            "upside_probability": round(float(upside_prob), 4),
            "volatility_amplification_probability": round(float(vol_amp_prob), 4),
            "last_close": float(last_close),
            "end_price_mean": end_mean,
            "end_price_min": end_min,
            "end_price_max": end_max,
            "end_price_change_pct_vs_last_close": round(float(end_change_pct), 6)
        },
        "image_path": str(image_path),
        "summary_cn": summary_cn
    }

    json_path = out_dir / f"{args.symbol}_forecast.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"JSON saved to: {json_path}")
    print("Done.")


if __name__ == '__main__':
    main()


