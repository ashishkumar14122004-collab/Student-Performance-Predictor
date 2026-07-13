"""
src/exception.py
----------------
Custom exception class that enriches error messages with the originating
Python script name and line number, making debugging far faster than
reading raw tracebacks.

Usage:
    try:
        ...
    except Exception as e:
        raise CustomException(e, sys) from e
"""

import sys
import logging

logger = logging.getLogger(__name__)


def error_message_detail(error: Exception, error_detail: sys) -> str:
    """
    Extracts the filename and line number from the traceback and builds
    a structured error message.

    Parameters
    ----------
    error        : The original exception instance.
    error_detail : The `sys` module (passed so we can call sys.exc_info()).

    Returns
    -------
    str : Formatted error string with file, line, and message.
    """
    # exc_info() returns (type, value, traceback); we only need the traceback
    _, _, exc_tb = error_detail.exc_info()

    # tb_frame.f_code.co_filename gives the absolute path of the offending file
    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno

    error_message = (
        f"Error occurred in python script name [{file_name}] "
        f"line number [{line_number}] "
        f"error message [{str(error)}]"
    )
    return error_message


class CustomException(Exception):
    """
    Project-wide exception that wraps any caught exception and injects
    contextual information (filename + line number) into the message.

    Parameters
    ----------
    error_message : The original exception or a plain string description.
    error_detail  : The `sys` module reference so traceback can be inspected.
    """

    def __init__(self, error_message: Exception, error_detail: sys):
        super().__init__(str(error_message))
        self.error_message = error_message_detail(error_message, error_detail=error_detail)

    def __str__(self) -> str:
        return self.error_message
