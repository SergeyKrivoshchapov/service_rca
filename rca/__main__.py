import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "train", "report"])
    parser.add_argument(
        "--campaign", type=Path, default=Path("campaigns_rca/stable_v5")
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        if not args.run or args.resume:
            parser.error("report требует --run с каталогом paper-models-*")
        from rca.report import report

        report(args.run)
        return
    if args.run or (args.action == "check" and args.resume):
        parser.error("Проверьте параметры запуска")
    from rca import baselines, train

    if args.action == "check":
        train.main(["--check"])
        baselines.main(["--check"])
        return
    opt = ["--campaign", str(args.campaign.resolve())]
    resume = ["--resume", str(args.resume)] if args.resume else []
    run = train.main(opt + resume)
    baselines.main(opt + ["--run", str(run)])


if __name__ == "__main__":
    main()
