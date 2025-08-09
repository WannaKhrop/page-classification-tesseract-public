"""
Streamlit app for page classification so that several pages can be uploaded.

Author: Ivan Khrop
Date: 4th of July 2024
"""

# imports
import streamlit as st
from pdf_redaction import delete_pages_pdf, extract_original_pages, cropp_pdf, image_to_bw
from PIL import Image
import json
import os
from pathlib import Path
from prompt_descriptor import PromptDescriptor
import logging
import zipfile
from io import BytesIO
import pandas as pd
import gc

from db_utils import (
    start_tesseract,
    stop_tesseract,
    register_user,
    update_user_activity,
)
import redis  # type: ignore
from time import sleep
from db_utils import HOST, DB_PORT, DECODE_RESPONSE

# set the title and some initial information
st.set_page_config(layout="wide")
st.title("Deleting pages from a PDF-Document")


@st.cache_resource
def get_redis_client() -> redis.Redis:
    """Create REDIS-Client for streamlit application."""
    return redis.Redis(host=HOST, port=DB_PORT, decode_responses=DECODE_RESPONSE)


redis_client = get_redis_client()

# configure logging
logging.basicConfig(
    level=logging.INFO,
    format="{asctime} - {levelname} - {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# use-cases
PATH_TO_PROMPTS = Path(__file__).parent.joinpath("page_removal_cases.json")
with open(PATH_TO_PROMPTS, "r") as use_cases_json:
    use_cases = json.load(use_cases_json)


def init():
    """Define all variables in streamlit.session_state."""
    # 1. Sign In Status of a User
    if "is_signed_in" in st.session_state:
        # clean memory
        del st.session_state.is_signed_in
        del st.session_state.user_login
    # assign new values
    st.session_state.is_signed_in = False
    st.session_state.user_login = ""

    # 2. Prompts that were selected by the user
    if "use_case" in st.session_state:
        del st.session_state.use_case
    # assign new values
    st.session_state.use_case = None

    # 3. Page Index for page that must be displayed on the screen
    if "original_page_idxs" in st.session_state or "processed_page_idxs" in st.session_state:
        del st.session_state.original_page_idxs
        del st.session_state.processed_page_idxs
    # assign new values
    st.session_state.original_page_idxs = dict()
    st.session_state.processed_page_idxs = dict()

    # 4. Flag that the selected document was processed using the selected prompts
    if "document_processed" in st.session_state:
        del st.session_state.documents_processed
    # assign new values
    st.session_state.documents_processed = False

    # 5. Name of a file that was selected for processing
    if "file_names" in st.session_state:
        del st.session_state.file_names
    # assign new values
    st.session_state.file_names = set()

    # 6. List of original pages and processed pages.
    if "original_pages" in st.session_state or "classification_results" in st.session_state:
        del st.session_state.original_pages
        del st.session_state.classification_results
        del st.session_state.documents_as_bytes
        del st.session_state.result_df
        del st.session_state.zip_buffer
        del st.session_state.document_processed
    # assign new values
    st.session_state.original_pages = dict()
    st.session_state.classification_results = dict()
    st.session_state.documents_as_bytes = dict()
    st.session_state.result_df = pd.DataFrame()
    st.session_state.zip_buffer = BytesIO()
    st.session_state.document_processed = False


def drop_state():
    """Clean all the important variables in the session state."""
    # release memory
    del st.session_state.original_pages
    del st.session_state.classification_results
    del st.session_state.documents_as_bytes
    del st.session_state.result_df
    del st.session_state.zip_buffer

    # reassign new values
    st.session_state.original_page_idxs = dict()
    st.session_state.processed_page_idxs = dict()
    st.session_state.document_processed = False
    st.session_state.original_pages = dict()
    st.session_state.classification_results = dict()
    st.session_state.documents_as_bytes = dict()
    st.session_state.result_df = pd.DataFrame()
    st.session_state.zip_buffer = BytesIO()


def move_page(
    idx_dict: dict[str, int],
    key: str,
    max_pages: int,
    go_left: bool = False,
    go_right: bool = False,
):
    """
    Update index of a page in the dictionary moving left or right.

    Parameters
    ----------
    idx_dict: dict[str, int]
        Dictionary to update.
    key: str
        Key to update.
    max_pages: int
        Maximal amount of pages for key.
    go_left: bool = False
        Do step left.
    go_right: bool = False
        Do step right.
    """
    # basic check
    assert not go_left or not go_right, "Choose only one direction."

    if go_left:
        idx_dict[key] -= 1
        idx_dict[key] = 1 if idx_dict[key] < 1 else idx_dict[key]
    elif go_right:
        idx_dict[key] += 1
        idx_dict[key] = max_pages if idx_dict[key] > max_pages else idx_dict[key]


# in case of processing the same document within one run of streamlit
# function to process pdf-pages
def process_document(
    prompt: PromptDescriptor, bytes_of_pdf: bytes = bytes()
) -> tuple[list[Image.Image], list[bool]]:
    """
    Process the provided document according to the prompt.

    Parameters
    ----------
    prompt: PromptDescriptor
        Prompt that is used for processing
    bytes_of_pdf: bytes
        Bytes of a pdf-file

    Returns
    -------
    tuple[list[Image.Image], list[bool]]
        List of original images, List of marks corresponding to the pages that must be deleted.
    """
    # extract original pages
    original_pages = extract_original_pages(bytes_of_pdf=bytes_of_pdf)
    # apply classifier
    clf_results = delete_pages_pdf(prompt=prompt, original_pages=original_pages)
    # convert images to Black-White to reduce memory consumption
    original_pages = [image_to_bw(page) for page in original_pages]

    return original_pages, clf_results


def main():
    """Run the application."""
    # request login and password from user
    if "is_signed_in" not in st.session_state:
        # read login and password from env. variables
        login_str = os.environ.get("REDACTION_LOGIN", "user")
        password_str = os.environ.get("REDACTION_PASSWORD", "user")
        # check if they are ok
        assert (
            login_str and password_str
        ), "Please provide account details as environmental variables REDACTION_LOGIN and REDACTION_PASSWORD"

        # parse all available logins and passwords
        logins = login_str.split(";")
        passwords = password_str.split(";")
        assert len(logins) == len(
            passwords
        ), "Amount of logins does not correspond to the amount of passwords"
        # define final logging keys
        login_keys = set(
            [(login + ";" + password) for login, password in zip(logins, passwords, strict=True)]
        )

        # get user login and password and check it
        user_login = st.text_input(label="login")
        user_password = st.text_input(label="password", type="password")
        key = user_login + ";" + user_password

        if st.button("Sign In"):
            if key in login_keys:
                # log the sucessful logging
                logging.info(msg=f"User {user_login} singned up in the application.")

                # basic initialization
                init()

                # save login data
                st.session_state.is_signed_in = True
                st.session_state.user_login = user_login
                register_user(st.session_state.user_login, redis_client=redis_client)
            else:
                # log the failed logging
                logging.info(msg=f"User {user_login} failed to sign in.")
                st.error("Please enter valid login and password.")

            # rerun the app
            st.rerun()

    # show interface to user
    else:
        # update user activity as user has rerun the page
        update_user_activity(st.session_state.user_login, redis_client=redis_client)

        # upload a pdf file
        st.write("Upload a PDF file that you want to process.")
        uploaded_files = st.file_uploader(
            "Choose a PDF document...", type=["pdf"], accept_multiple_files=True
        )

        # option to select a use-case from the list
        use_case = st.selectbox(
            label="Select the type of sensitive information", options=use_cases, index=None
        )

        # if use-case was changed
        if st.session_state.use_case != use_case:
            # clean the memory and drop all variables
            drop_state()
            st.session_state.use_case = use_case

        # run the demo
        if uploaded_files is not None and len(uploaded_files) > 0:
            files = set([file.name for file in uploaded_files])

            # in case that we have a new file -> update the state
            if st.session_state.file_names != files:
                # clean the memory and drop all variables
                drop_state()

                st.session_state.file_names = files

                # log the successfull document upload
                logging.info(
                    msg=f"User {st.session_state.user_login} uploaded docuements: {", ".join(files)}"
                )

            if use_case:
                selected_prompt: PromptDescriptor = PromptDescriptor(
                    name=use_case, patterns=use_cases[use_case]
                )

                if st.button("Process document") and not st.session_state.document_processed:
                    # clean the memory and drop all variables
                    drop_state()

                    # process each file
                    df_dict: dict[str, list[int]] = dict()
                    for uploaded_file in uploaded_files:
                        # wait till there are free instances of Tesseract
                        while not start_tesseract(
                            st.session_state.user_login, redis_client=redis_client
                        ):
                            sleep(5.0)

                        # log start of processing
                        logging.info(
                            msg=f"User {st.session_state.user_login} started processing the document {uploaded_file.name}"
                        )

                        # read file
                        uploaded_file_bytes = uploaded_file.getvalue()

                        # process file
                        pages, results = process_document(
                            prompt=selected_prompt, bytes_of_pdf=uploaded_file_bytes
                        )

                        # save results
                        st.session_state.original_pages[uploaded_file.name] = pages
                        st.session_state.classification_results[uploaded_file.name] = results
                        st.session_state.documents_as_bytes[
                            uploaded_file.name
                        ] = uploaded_file_bytes
                        df_dict[uploaded_file.name] = [
                            len(pages),
                            len(pages) - sum(results),
                            sum(results),
                        ]
                        st.session_state.original_page_idxs[uploaded_file.name] = len(pages)
                        st.session_state.processed_page_idxs[uploaded_file.name] = len(pages) - sum(
                            results
                        )

                        # log end of processing
                        logging.info(
                            msg=f"User {st.session_state.user_login} finished processing the documents {uploaded_file.name}"
                        )

                        # stop Tesseract instance
                        stop_tesseract(st.session_state.user_login, redis_client=redis_client)

                    # document is finished and can be displayed
                    st.session_state.document_processed = True
                    st.session_state.result_df = pd.DataFrame.from_dict(
                        df_dict,
                        orient="index",
                        columns=[
                            "Original amount of pages",
                            "Amount of pages after processing",
                            "Amount of pages for removal",
                        ],
                    )

                    # create a buffer that can be downloaded later
                    st.session_state.zip_buffer = BytesIO()
                    with zipfile.ZipFile(st.session_state.zip_buffer, "w") as zip_file:
                        for document in st.session_state.file_names:
                            # keep only the resting pages
                            pdf_doc = cropp_pdf(
                                resting_pages=[
                                    i
                                    for i, mark in enumerate(
                                        st.session_state.classification_results[document]
                                    )
                                    if not mark
                                ],
                                original_document_bytes=st.session_state.documents_as_bytes[
                                    document
                                ],
                            )

                            # save the pdf
                            pdf_doc.name = document.rstrip(".pdf") + "_redacted_" + ".pdf"
                            zip_file.writestr(
                                zinfo_or_arcname=pdf_doc.name, data=pdf_doc.getvalue()
                            )

                    # Reset the buffer position to the beginning
                    st.session_state.zip_buffer.seek(0)

                if st.session_state.document_processed:
                    # select a document to display
                    selected_doc = st.dataframe(
                        data=st.session_state.result_df,
                        selection_mode="single-row",
                        on_select="rerun",
                    )

                    if selected_doc and len(selected_doc.selection.rows) > 0:
                        selected_row_idx: int = selected_doc.selection["rows"][
                            0
                        ]  # Get the index of the selected row
                        doc_to_show = st.session_state.result_df.iloc[
                            selected_row_idx
                        ].name  # Retrieve the name of the selected document
                    else:
                        doc_to_show = st.session_state.result_df.iloc[
                            0
                        ].name  # nothing selected, show only the first document

                    # read pages of this doc and results
                    original_pages = st.session_state.original_pages[doc_to_show]
                    clf_results = st.session_state.classification_results[doc_to_show]

                    # downloading documents
                    download_this, download_all = st.columns(2)

                    with download_this:
                        # create document
                        doc_to_download = cropp_pdf(
                            resting_pages=[i for i, mark in enumerate(clf_results) if not mark],
                            original_document_bytes=st.session_state.documents_as_bytes[
                                doc_to_show
                            ],
                        )
                        # create file name
                        processed_file_name = doc_to_show.rstrip(".pdf") + "_redacted_" + ".pdf"

                        st.download_button(
                            label="Download redacted document",
                            data=doc_to_download,
                            file_name=processed_file_name,
                            mime="application/pdf",
                            # log the click of this button
                            on_click=lambda: logging.info(
                                msg=f"User {st.session_state.user_login} downloaded the processed document {processed_file_name}"
                            ),
                        )

                    with download_all:
                        # download as an archive
                        st.download_button(
                            label="Download All PDFs",
                            data=st.session_state.zip_buffer.getvalue(),
                            file_name="all_pdfs.zip",
                            mime="application/zip",
                            # log the click of this button
                            on_click=lambda: logging.info(
                                msg=f"User {st.session_state.user_login} downloaded all the processed documents."
                            ),
                        )

                    # split the layout in two columns
                    original_doc_col, processed_doc_col = st.columns(2)

                    # show the original page
                    with original_doc_col:
                        # get amount of original pages
                        n_original_pages = len(original_pages)

                        # show information about document and pages
                        st.subheader("Original Document")
                        st.write(
                            f"Page {st.session_state.original_page_idxs[doc_to_show]} / {n_original_pages}"
                        )
                        # create buttons for navigation
                        button_left, button_right = st.columns(2)
                        with button_left:
                            go_left = st.button(
                                label="<<", key="go left original", use_container_width=True
                            )

                        with button_right:
                            go_right = st.button(
                                label=r"\>>", key="go right original", use_container_width=True
                            )

                        # move left or right or stay
                        move_page(
                            idx_dict=st.session_state.original_page_idxs,
                            key=doc_to_show,
                            max_pages=n_original_pages,
                            go_left=go_left,
                            go_right=go_right,
                        )
                        # rerun in case of update
                        if go_left or go_right:
                            st.rerun()

                        # current page to show
                        page_original = original_pages[
                            st.session_state.original_page_idxs[doc_to_show] - 1
                        ]

                        # show page
                        st.image(page_original, use_column_width=True)

                    # show the pages after processing
                    with processed_doc_col:
                        # get amount of pages after processing
                        n_processed_pages = len(original_pages) - sum(clf_results)
                        # split all pages in two categories
                        resting_pages = [
                            original_pages[i] for i, mark in enumerate(clf_results) if not mark
                        ]

                        # show information about the processed document
                        st.subheader("Processed Document")
                        st.write(
                            f"Page {st.session_state.processed_page_idxs[doc_to_show]} / {n_processed_pages}"
                        )
                        # create buttons for navigation
                        button_left, button_right = st.columns(2)
                        with button_left:
                            go_left = st.button(
                                label="<<", key="go left processed", use_container_width=True
                            )

                        with button_right:
                            go_right = st.button(
                                label=r"\>>", key="go right processed", use_container_width=True
                            )

                        # move left or right or stay
                        move_page(
                            idx_dict=st.session_state.processed_page_idxs,
                            key=doc_to_show,
                            max_pages=n_processed_pages,
                            go_left=go_left,
                            go_right=go_right,
                        )
                        # rerun in case of update
                        if go_left or go_right:
                            st.rerun()

                        # current page to show
                        page_processed = resting_pages[
                            st.session_state.processed_page_idxs[doc_to_show] - 1
                        ]

                        # show page
                        st.image(page_processed, use_column_width=True)


if __name__ == "__main__":
    gc.enable()
    main()
    gc.collect()
