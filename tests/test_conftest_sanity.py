"""The fixtures must hit a real backend, not a mock."""
import mlflow


def test_tracking_uri_is_sqlite(tracking_uri):
    assert tracking_uri.startswith("sqlite:///")


def test_manager_writes_to_the_real_store(manager, tracking_uri):
    run_id = manager.start_run(experiment_name="sanity")
    manager.log_metrics({"score": 0.5})
    manager.end_run()

    # Read it back through an independent client: proves it was persisted.
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    assert client.get_run(run_id).data.metrics["score"] == 0.5


def test_store_is_isolated_between_tests_1(manager):
    """Each test gets a fresh store, so this name is never pre-existing.

    This test and test_store_is_isolated_between_tests_2 both create an
    experiment with the same name. That only passes for both if the two
    tests genuinely run against separate stores: a shared store would fail
    the first assertion in whichever test runs second, because it would
    already see the experiment the other test created.
    """
    probe = "name = 'isolation_probe'"
    assert manager.client.search_experiments(filter_string=probe) == []
    manager.setup_experiment(experiment_name="isolation_probe")
    assert manager.client.search_experiments(filter_string=probe) != []


def test_store_is_isolated_between_tests_2(manager):
    """Same experiment name as test_store_is_isolated_between_tests_1.

    See that test's docstring: this only passes alongside it if the
    fixture truly gives each test its own store.
    """
    probe = "name = 'isolation_probe'"
    assert manager.client.search_experiments(filter_string=probe) == []
    manager.setup_experiment(experiment_name="isolation_probe")
    assert manager.client.search_experiments(filter_string=probe) != []
