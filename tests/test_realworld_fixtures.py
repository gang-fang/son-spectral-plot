import subprocess
from pathlib import Path


def _read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_cli_realworld_fixtures_match_expected(tmp_path: Path):
    out_dir = tmp_path / "out"
    data_dir = Path(__file__).parent / "data"
    exp_dir = Path(__file__).parent / "expected"

    # Run CLI on directory with pattern
    cmd = [
        "son-spectral",
        "--input",
        str(data_dir),
        "--pattern",
        "Q*.tsv",
        "--output",
        str(out_dir),
        "--jobs",
        "1",
    ]
    # Note: This will fail until the algorithm is implemented.
    subprocess.run(cmd, check=True)

    # Per-file outputs should exist
    q3_out = out_dir / "Q3UJK4"
    q8_out = out_dir / "Q8R5H1"
    assert q3_out.exists()
    assert q8_out.exists()

    # Compare exact signal IDs (order matters)
    assert _read_lines(q3_out) == _read_lines(exp_dir / "Q3UJK4.signal.txt")
    assert _read_lines(q8_out) == _read_lines(exp_dir / "Q8R5H1.signal.txt")

    # Summary must exist and have expected counts at least for these two files
    summary = (out_dir / "summary.tsv").read_text(encoding="utf-8").splitlines()
    assert summary[0].strip() == "file\tn_total\tn_signal\tn_noise\ttime_sec\tsuccess"
    joined = "\n".join(summary[1:])
    assert "Q3UJK4.tsv" in joined and "\t1049\t73\t976\t" in joined
    assert "Q8R5H1.tsv" in joined and "\t1027\t74\t953\t" in joined


def test_insufficient_data_warns_and_skips(tmp_path: Path):
    out_dir = tmp_path / "out"
    data_dir = Path(__file__).parent / "data"
    tiny = data_dir / "tiny_insufficient.tsv"

    cmd = [
        "son-spectral",
        "--input",
        str(tiny),
        "--output",
        str(out_dir),
        "--jobs",
        "1",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    # Should not hard-fail; it should return 0 after producing summary.tsv
    assert p.returncode == 0
    assert "Insufficient data" in p.stderr
    assert not (out_dir / "tiny_insufficient").exists()
    assert (out_dir / "summary.tsv").exists()
