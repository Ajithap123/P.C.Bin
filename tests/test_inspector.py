"""Smoke test for the OpenCV PCB inspection engine."""

from backend.inspector import generate_sample_pair, inspect_arrays


def test_sample_board_detects_faults():
    golden, test = generate_sample_pair()
    result = inspect_arrays(golden, test)

    assert result["status"] == "FAIL", "Expected injected faults to fail inspection"
    assert result["inliers"] >= 15, f"Expected solid homography inliers, got {result['inliers']}"
    assert result["defect_count"] >= 2, f"Expected at least 2 defects, got {result['defect_count']}"

    print(
        f"PASS: detected {result['defect_count']} defects | "
        f"SSIM={result['ssim_score']} | inliers={result['inliers']} | "
        f"latency={result['processing_ms']}ms"
    )
    for d in result["defects"]:
        print(f"  - #{d['id']} {d['label']} @ ({d['x']},{d['y']}) {d['w']}x{d['h']} area={d['area']}")


if __name__ == "__main__":
    test_sample_board_detects_faults()
