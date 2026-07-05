from analysis.auto_refresh import SingleDeviceAutoRefresh


class StubRunner:
    def __init__(self):
        self.calls = 0

    def run(self):
        self.calls += 1
        return 8


def test_refresh_runs_when_source_has_newer_data():
    runner = StubRunner()
    service = SingleDeviceAutoRefresh(
        runner=runner,
        get_result_latest_time=lambda: "2026-04-21 14:15:20",
        get_source_latest_time=lambda: "2026-04-21 14:20:24",
    )

    ran = service.refresh_once()

    assert ran is True
    assert runner.calls == 1


def test_refresh_skips_when_result_is_already_latest():
    runner = StubRunner()
    service = SingleDeviceAutoRefresh(
        runner=runner,
        get_result_latest_time=lambda: "2026-04-21 14:20:24",
        get_source_latest_time=lambda: "2026-04-21 14:20:24",
    )

    ran = service.refresh_once()

    assert ran is False
    assert runner.calls == 0
