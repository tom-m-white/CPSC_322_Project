"""
Programmer: Tom White
Course: CPSC 322, Pa #6
Date: 2026-12-8
"""

import copy
import csv
from tabulate import tabulate


class MyPyTable:
    """Represents a 2D table of data with column names.

    Attributes:
        column_names (list of str): M column names
        data (list of list of obj): 2D data structure storing mixed type data.
            There are N rows by M columns.
    """

    def __init__(self, column_names=None, data=None):
        """Initializer for MyPyTable.

        Parameters:
            column_names (list of str): initial M column names (None if empty)
            data (list of list of obj): initial table data in shape NxM (None if empty)
        """
        if column_names is None:
            column_names = []
        self.column_names = copy.deepcopy(column_names)
        if data is None:
            data = []
        self.data = copy.deepcopy(data)

    def pretty_print(self):
        """Prints the table in a nicely formatted grid structure."""
        print(tabulate(self.data, headers=self.column_names))

    def get_shape(self):
        """Computes the dimension of the table (N x M).

        Returns:
            tuple: (N, M) where N is number of rows and M is number of columns
        """
        return len(self.data), len(self.column_names)

    def get_column(self, col_identifier, include_missing_values=True):
        """Extracts a column from the table data as a list.

        Parameters:
            col_identifier (str or int): string for a column name or int
                for a column index
            include_missing_values (bool): True if missing values ("NA")
                should be included in the column, False otherwise.

        Returns:
            list of obj: 1D list of values in the column

        Raises:
            ValueError: if col_identifier is invalid
        """
        if isinstance(col_identifier, str):
            col_index = self.column_names.index(col_identifier)
        elif isinstance(col_identifier, int) and 0 <= col_identifier < len(self.column_names):
            col_index = col_identifier
        else:
            raise ValueError(f"Invalid column identifier: {col_identifier!r}")

        column = []
        for row in self.data:
            if include_missing_values or row[col_index] != "NA":
                column.append(row[col_index])
        return column

    def convert_to_numeric(self):
        """Try to convert each value in the table to a numeric type (float).

        Notes:
            Leaves values as-is that cannot be converted to numeric.
        """
        for row in self.data:
            for col_index, value in enumerate(row):
                try:
                    row[col_index] = float(value)
                except (ValueError, TypeError):
                    # Text and other nonnumeric values keep their original value.
                    pass

    def drop_rows(self, row_indexes_to_drop):
        """Remove rows from the table data.

        Parameters:
            row_indexes_to_drop (list of int): list of row indexes to remove from the table data.
        """
        # Select by original indexes so removing a row cannot shift later indexes.
        self.data = [row for index, row in enumerate(self.data)
                     if index not in row_indexes_to_drop]

    def load_from_file(self, filename):
        """Load column names and data from a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to open and load the contents of.

        Returns:
            MyPyTable: returns self so the caller can write code like
                table = MyPyTable().load_from_file(fname)

        Notes:
            Uses the csv module.
            First row of CSV file is assumed to be the header.
            Calls convert_to_numeric() after load.
        """
        with open(filename, "r", newline="") as infile:
            reader = csv.reader(infile)
            self.column_names = next(reader, [])
            self.data = list(reader)
        self.convert_to_numeric()
        return self

    def save_to_file(self, filename):
        """Save column names and data to a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to save the contents to.

        Notes:
            Uses the csv module.
        """
        with open(filename, "w", newline="") as outfile:
            writer = csv.writer(outfile)
            writer.writerow(self.column_names)
            writer.writerows(self.data)

    def find_duplicates(self, key_column_names):
        """Returns a list of indexes representing duplicate rows.
        Rows are identified uniquely based on key_column_names.

        Parameters:
            key_column_names (list of str): column names to use as row keys.

        Returns:
            list of int: list of indexes of duplicate rows found

        Notes:
            Subsequent occurrence(s) of a row are considered the duplicate(s).
            The first instance of a row is not considered a duplicate.
        """
        key_indexes = [self.column_names.index(name) for name in key_column_names]
        seen_keys = []
        duplicate_indexes = []
        for row_index, row in enumerate(self.data):
            key = [row[index] for index in key_indexes]
            if key in seen_keys:
                duplicate_indexes.append(row_index)
            else:
                seen_keys.append(key)
        return duplicate_indexes

    def remove_rows_with_missing_values(self):
        """Remove rows from the table data that contain a missing value ("NA")."""
        self.data = [row for row in self.data if "NA" not in row]

    def replace_missing_values_with_column_average(self, col_name):
        """For columns with continuous data, fill missing values in a column
        by the column's original average.

        Parameters:
            col_name (str): name of column to fill with the original average (of the column).

        Notes:
            If there are no observed values, leaves the column unchanged.
        """
        col_index = self.column_names.index(col_name)
        values = self.get_column(col_name, include_missing_values=False)
        if not values:
            return
        average = sum(values) / len(values)
        for row in self.data:
            if row[col_index] == "NA":
                row[col_index] = average

    def compute_summary_statistics(self, col_names):
        """Calculates summary stats for this MyPyTable and stores the stats in a new MyPyTable.
            min: minimum of the column
            max: maximum of the column
            mid: mid-value (AKA mid-range) of the column
            avg: mean of the column
            median: median of the column

        Parameters:
            col_names (list of str): names of the numeric columns to compute summary stats for.

        Returns:
            MyPyTable: stores the summary stats computed. The column names and their order
                is as follows: ["attribute", "min", "max", "mid", "avg", "median"]

        Notes:
            Missing values in the columns to compute summary stats
            should be ignored.
            Assumes col_names only contains the names of columns with numeric data.
            Columns with no observed values do not produce a statistics row.
        """
        stats_header = ["attribute", "min", "max", "mid", "avg", "median"]
        stats_data = []
        for col_name in col_names:
            values = sorted(self.get_column(col_name, include_missing_values=False))
            if not values:
                continue
            minimum = values[0]
            maximum = values[-1]
            midpoint = (minimum + maximum) / 2
            average = sum(values) / len(values)
            middle_index = len(values) // 2
            if len(values) % 2 == 0:
                median = (values[middle_index - 1] + values[middle_index]) / 2
            else:
                median = values[middle_index]
            stats_data.append([col_name, minimum, maximum, midpoint, average, median])
        return MyPyTable(stats_header, stats_data)

    def perform_inner_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable inner joined
        with other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the inner joined table.
        """
        left_key_indexes = [self.column_names.index(name) for name in key_column_names]
        right_key_indexes = [other_table.column_names.index(name) for name in key_column_names]
        right_value_indexes = [index for index, name in enumerate(other_table.column_names)
                               if name not in key_column_names]
        joined_header = self.column_names + [other_table.column_names[index]
                                             for index in right_value_indexes]
        joined_data = []
        for left_row in self.data:
            left_key = [left_row[index] for index in left_key_indexes]
            for right_row in other_table.data:
                right_key = [right_row[index] for index in right_key_indexes]
                if left_key == right_key:
                    # keep every matching pair, including repeated keys on either side
                    joined_data.append(left_row + [right_row[index]
                                                   for index in right_value_indexes])
        return MyPyTable(joined_header, joined_data)

    def perform_full_outer_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable fully outer joined with
        other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the fully outer joined table.

        Notes:
            Pads attributes with missing values with "NA".
        """
        # starts with all matching pairs, then add rows that have no matching key
        joined = self.perform_inner_join(other_table, key_column_names)
        left_key_indexes = [self.column_names.index(name) for name in key_column_names]
        right_key_indexes = [other_table.column_names.index(name) for name in key_column_names]
        right_value_indexes = [index for index, name in enumerate(other_table.column_names)
                               if name not in key_column_names]
        left_keys = [[row[index] for index in left_key_indexes] for row in self.data]
        right_keys = [[row[index] for index in right_key_indexes] for row in other_table.data]

        for left_row, key in zip(self.data, left_keys):
            if key not in right_keys:
                joined.data.append(left_row + ["NA"] * len(right_value_indexes))

        # right rows still need their keys placed in the left tables key columns
        for right_row, key in zip(other_table.data, right_keys):
            if key not in left_keys:
                padded_left = ["NA"] * len(self.column_names)
                for left_index, right_index in zip(left_key_indexes, right_key_indexes):
                    padded_left[left_index] = right_row[right_index]
                joined.data.append(padded_left + [right_row[index]
                                                 for index in right_value_indexes])
        return MyPyTable(joined.column_names, joined.data)
