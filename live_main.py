"""Live-анализатор спектра со звуком.

  python live_main.py gen sine:440 am:1000:50:0.8@0.5 pink@0.05
  python live_main.py gen chirp:100:12000
  python live_main.py file path/to/audio.flac --start 10
  python live_main.py mic

Типы сигналов для gen: см. live/sources.py -> parse_signal_spec.
"""

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--fft", type=int, default=4096,
                        help="размер окна БПФ (по умолчанию 4096)")
    common.add_argument("--block", type=int, default=1024,
                        help="размер аудио-блока; меньше = меньше задержка, больше риск щелчков")
    common.add_argument("--fps", type=int, default=60, help="частота обновления графика")
    common.add_argument("--renderer", choices=["qt", "opengl", "wgpu"], default="qt")
    common.add_argument("--device", default=None, help="индекс или имя аудиоустройства")

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    g = sub.add_parser("gen", parents=[common], help="сигналы из signals/")
    g.add_argument("specs", nargs="+", help="например: sine:440 am:1000:50:0.8@0.5 pink@0.05")
    g.add_argument("--fs", type=int, default=44100, help="частота дискретизации")
    g.add_argument("--loop", type=float, default=2.0, help="длина петли, с")

    f = sub.add_parser("file", parents=[common], help="аудиофайл")
    f.add_argument("path")
    f.add_argument("--start", type=float, default=0.0, help="с какой секунды")
    f.add_argument("--dur", type=float, default=0.0, help="сколько секунд (0 = весь файл)")
    f.add_argument("--no-loop", action="store_true", help="не зацикливать")
    f.add_argument("--channel", default="mix", help="mix, 0 или 1")

    m = sub.add_parser("mic", parents=[common], help="микрофон / линейный вход")
    m.add_argument("--fs", type=int, default=44100)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from live.sources import FileSource, GeneratorSource, MicSource, parse_signal_spec

    device = args.device
    if device is not None and device.isdigit():
        device = int(device)

    if args.mode == "gen":
        sigs = [parse_signal_spec(s) for s in args.specs]
        source = GeneratorSource(sigs, fs=args.fs, loop_s=args.loop,
                                 name=" + ".join(args.specs))
    elif args.mode == "file":
        ch = args.channel if args.channel == "mix" else int(args.channel)
        source = FileSource(args.path, start_s=args.start, dur_s=args.dur,
                            loop=not args.no_loop, channel=ch)
    else:
        source = MicSource(fs=args.fs)

    try:
        from live.app import run
    except ImportError as exc:
        print(f"Не хватает библиотеки: {exc}\n"
              "Установите: pip install pyqtgraph PyQt6 sounddevice soundfile")
        return 1

    try:
        run(source, fft_size=args.fft, block=args.block, fps=args.fps, device=device,
            renderer=args.renderer)
    except (ImportError, RuntimeError) as exc:
        print(f"Ошибка запуска: {exc}")
        return 1
    except OSError as exc:        # например, нет PortAudio / звуковой карты
        print(f"Ошибка аудио: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
