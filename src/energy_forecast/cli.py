import argparse
import json
from .pipeline import run_pipeline

def main():
    p=argparse.ArgumentParser(description="PJM electricity demand pipeline")
    p.add_argument("--mode", choices=["demo", "eia", "eia-file"], default="demo")
    p.add_argument("--start", default="2025-01-01T00")
    p.add_argument("--end", default="2025-12-31T23")
    p.add_argument("--out", default="outputs")
    p.add_argument("--input", help="Local exported EIA CSV (for --mode eia-file)")
    p.add_argument("--forecast-design", choices=["block-day-ahead", "legacy-lag24"], default="block-day-ahead")
    args=p.parse_args()
    result=run_pipeline(mode=args.mode,out_dir=args.out,start=args.start,end=args.end,forecast_design=args.forecast_design,input_file=args.input)
    print(json.dumps({"mode":result["mode"],"quality":result["quality"],"models":result["backtest"]["models"]},indent=2))

if __name__=="__main__": main()
