"""
Test in terms of classification accuracy for PDF-Page-Classification-App.

Author: Ivan Khrop
Date: 05.11.2024
"""


def get_list_from_string(line: str) -> list[int]:
    """Convert line that looks like [1, 2, 4, 5] into the list of integers."""
    elements = line.strip("[]").split(", ")
    try:
        return list(map(int, elements))
    except ValueError:
        return list()


def test_page_classification_acc(apply_test: bool = False):
    """
    Run over test data and make sure that the current versions provides some quality.

    Parameters
    ----------
    apply_test: bool = False
        To skip long test before commit. Use it to run tests manually.
    """
    if not apply_test:
        assert True
        return

    # basic imports
    from pathlib import Path
    import pandas as pd
    import json
    from PIL import Image
    from tqdm import tqdm
    from sklearn.metrics import confusion_matrix

    # predefined data for testing
    TEST_DATA_PATH = Path(__file__).parent.joinpath("data")
    SOURCE_FILES_PATH = Path(__file__).parent

    # minimal accuracy
    MIN_ACC = 0.97
    MIN_PR = 0.999

    # files that will be tested
    from pdf_redaction import (  # type: ignore  # noqa: E402
        extract_original_pages,
        delete_page_pdf,
    )
    from prompt_descriptor import PromptDescriptor  # type: ignore # noqa: E402

    # read prompts
    PATH_TO_PROMPTS = SOURCE_FILES_PATH.joinpath("page_removal_cases.json")
    with open(PATH_TO_PROMPTS, "r") as use_cases_json:
        use_cases = json.load(use_cases_json)

    # constants with names of columns and other data
    DATA_TYPE = "DataType"
    PAGES_TO_REMOVE = "Pages To Remove"
    DOCUMENT = "Document"
    TP, TN, FP, FN, ACC = "TP", "TN", "FP", "FN", "ACC"
    PR, RC, F1 = "PR", "RC", "F1"

    # def test_pdf_redaction():
    test_files = list(TEST_DATA_PATH.glob("*.pdf"))
    test_df = pd.read_excel(TEST_DATA_PATH.joinpath("page_classification_validation.xlsx"))

    # check tat there is test data and check possible data types
    assert len(test_files) > 0, "No test files."
    assert set(use_cases.keys()) == set(
        test_df[DATA_TYPE].unique()
    ), "Not all prompts are covered or data is wrong."

    # define results
    resulting_columns = [DOCUMENT, DATA_TYPE, TP, TN, FP, FN, ACC]
    results_df = pd.DataFrame(columns=resulting_columns)

    # go over all test files
    for file_path in tqdm(iterable=test_files, desc="Processing documents"):
        # get name and check that this file is in test dataset
        file_name = file_path.parts[-1]
        assert (
            file_name in test_df[DOCUMENT].unique()
        ), f"File {file_name} does not belong to test dataset"

        # extract pages
        original_pages: list[Image.Image] = extract_original_pages(path_to_pdf=file_path)

        # apply query
        for use_case in use_cases:
            # create a prompt
            prompt: PromptDescriptor = PromptDescriptor(name=use_case, patterns=use_cases[use_case])

            # process all pages of a document
            predicts: list[bool] = [
                delete_page_pdf(prompt=prompt, original_page=page) for page in original_pages
            ]

            # get ground True data
            df = test_df.where(
                (test_df[DOCUMENT] == file_name) & (test_df[DATA_TYPE] == prompt.name)
            ).dropna()
            # indexes of pages that are interesting
            idx_pages = set(list(df[PAGES_TO_REMOVE].apply(get_list_from_string).sum()))
            val_data: list[bool] = list(map(lambda x: x in idx_pages, range(len(original_pages))))

            # the following situations are possible
            if len(predicts) > 0 and len(val_data) > 0:
                # create confusion matrix and get rates
                matrix = confusion_matrix(val_data, predicts, labels=[True, False])
                # get rates
                tp_rate = matrix[0][0] / len(original_pages)
                tn_rate = matrix[1][1] / len(original_pages)
                fp_rate = matrix[1][0] / len(original_pages)
                fn_rate = matrix[0][1] / len(original_pages)
                acc = (matrix[0][0] + matrix[1][1]) / len(original_pages)
            elif len(predicts) > 0:
                # rates
                tp_rate = 0
                tn_rate = 1.0 - len(predicts) / len(original_pages)
                fp_rate = len(predicts) / len(original_pages)
                fn_rate = 0
                acc = tn_rate
            else:
                # impossible case
                assert False, "Impossible case! No predictions!"  # noqa: B011

            # save the results
            results_df.loc[len(results_df)] = [
                file_name,
                prompt.name,
                tp_rate,
                tn_rate,
                fp_rate,
                fn_rate,
                acc,
            ]

    # gather Precision and Recall
    statistics = results_df.groupby(DATA_TYPE).agg(
        {ACC: "mean", TP: "mean", TN: "mean", FP: "mean", FN: "mean"}
    )
    statistics[PR] = statistics[TP] / (statistics[TP] + statistics[FP])
    statistics[RC] = statistics[TP] / (statistics[TP] + statistics[FN])
    statistics[statistics.loc[:, [PR, RC]] > 1.0] = 1.0
    # get F1
    statistics[F1] = (2.0 * statistics[PR] * statistics[RC]) / (statistics[PR] + statistics[RC])

    # print the results
    print(120 * "=")
    print(results_df.to_string())
    print(120 * "=")
    print(statistics.to_string())
    print(120 * "=")

    # check accuracy
    for use_case in use_cases:
        # if low, then stop test and print results
        if statistics.loc[use_case, ACC] < MIN_ACC:
            assert False, f"Accuracy for {use_case} is too low."  # noqa: B011

        if statistics.loc[use_case, PR] < MIN_PR:
            assert False, f"Precision for {use_case} is too low."  # noqa: B011


# call test !!!
test_page_classification_acc(apply_test=True)