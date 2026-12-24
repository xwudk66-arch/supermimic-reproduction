def pytest_addoption(parser):
    parser.addoption(
        "--reference",
        action="store_true",
        help="Use official SuperMimic instead of student code",
    )
