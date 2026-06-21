from urban_shade.notebook_checks import run_notebook_checks


def test_dependency_free_notebook_checks_pass():
    report = run_notebook_checks()
    assert report["all_passed"], report

