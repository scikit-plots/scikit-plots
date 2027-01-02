from __future__ import annotations

import inspect
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import re
import warnings

from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier

from .... import api
from ....decile import kds
from ....decile.kds import decile_table
from ...metrics import plot_calibration, plot_precision_recall, plot_roc
from ..validation import (
    validate_inputs,
    validate_plotting_kwargs_decorator,
    validate_shapes_decorator,
    validate_y_probas_bounds_decorator,
    validate_y_probas_decorator,
    validate_y_true_decorator,
)


# Assume validate_plotting_kwargs and validate_plotting_decorator are already imported
class TestValidatePlottingKwargs:
    """Test suite for validate_plotting_kwargs and validate_plotting_kwargs_decorator"""

    @pytest.fixture(autouse=True)
    def setUp(self):
        """Set up the test environment."""
        np.random.seed(0)
        plt.close("all")

    @pytest.fixture(autouse=True)
    def tearDown(self):
        """Set up the test environment."""
        plt.close("all")

    def dummy_function(self, *args, **kwargs):
        """
        A method that demonstrates the use of the validate_plotting_kwargs_decorator.

        This method wraps another function in the validate_plotting_kwargs_decorator
        to validate the (fig, ax) before returning them.

        Parameters
        ----------
        - fig: The figure object to be validated (optional).
        - ax: The axes object to be validated (optional).
        - figsize: The size of the figure (optional).

        Returns
        -------
        - Tuple of (fig, ax) if the inputs are valid.

        """

        @validate_plotting_kwargs_decorator
        def inner_dummy_function(
            *args, fig=None, ax=None, figsize=None, nrows=1, ncols=1, index=1, **kwargs
        ):
            """
            A dummy plotting function that demonstrates the use of the validate_plotting_kwargs_decorator.

              This function is decorated to validate its inputs before execution.

            Parameters
            ----------
            - fig: The figure object to be validated (optional).
            - ax: The axes object to be validated (optional).
            - figsize: The size of the figure (optional).

            Returns
            -------
              - Tuple of (fig, ax) if the inputs are valid.

            """
            # Return the provided figure and axes objects
            return fig, ax

        # Call the inner function with the provided arguments
        return inner_dummy_function(*args, **kwargs)

    # Test case 1: No fig or ax provided (should create new ones)
    def test_no_fig_no_ax(self):
        """Test case: No fig or ax provided (should create new ones)."""
        fig, ax = self.dummy_function()
        assert isinstance(
            fig, mpl.figure.Figure
        ), "Expected a Figure object to be created"
        assert isinstance(ax, mpl.axes.Axes), "Expected an Axes object to be created"

    # Test case 2: Only fig provided (should add subplot to fig)
    def test_fig_only(self):
        """Test case: Only fig provided (should add subplot to fig)."""
        fig = plt.figure()
        new_fig, _ = self.dummy_function(fig=fig)
        assert isinstance(
            new_fig, mpl.figure.Figure
        ), "Expected a Figure object to be returned"

    # Test case 3: Only ax provided (should use the provided ax)
    def test_ax_only(self):
        """Test case: Only ax provided (should use the provided ax)."""
        fig, ax = plt.subplots()
        new_fig, new_ax = self.dummy_function(ax=ax)
        assert new_fig == fig, "Expected the original Figure to be returned"
        assert new_ax == ax, "Expected the original Axes to be used"

    # Test case 4: Both fig and ax provided (should use both)
    def test_fig_and_ax(self):
        """Test case: Both fig and ax provided (should use both)."""
        fig, ax = plt.subplots()
        new_fig, new_ax = self.dummy_function(fig=fig, ax=ax)
        assert new_fig == fig, "Expected the provided Figure to be returned"
        assert new_ax == ax, "Expected the provided Axes to be used"

    # Test case 5: Invalid ax type (should raise ValueError)
    def test_invalid_ax(self):
        """Test case: Invalid ax type (should raise ValueError)."""
        with pytest.raises(
            ValueError, match="Each item in ax must be an instance of matplotlib.axes.Axes"
        ):
            self.dummy_function(ax="invalid_ax")

    # Test case 6: Invalid fig type (should raise ValueError)
    def test_invalid_fig(self):
        """Test case: Invalid fig type (should raise ValueError)."""
        with pytest.raises(
            ValueError,
            match="Provided fig must be an instance of matplotlib.figure.Figure",
        ):
            self.dummy_function(fig="invalid_fig")

    # Test case 7: Decorator test (valid case)
    def test_decorator_creates_fig_and_ax(self):
        """Test case: Decorator creates fig and ax (valid case)."""
        fig, ax = self.dummy_function()
        assert isinstance(
            fig, mpl.figure.Figure
        ), "Expected a Figure object to be created by the decorator"
        assert isinstance(
            ax, mpl.axes.Axes
        ), "Expected an Axes object to be created by the decorator"

    # Test case 8: Decorator with provided fig and ax
    def test_decorator_with_fig_and_ax(self):
        """Test case: Decorator with provided fig and ax."""
        fig, ax = plt.subplots()
        new_fig, new_ax = self.dummy_function(fig=fig, ax=ax)
        assert (
            new_fig == fig
        ), "Expected the provided Figure to be used by the decorator"
        assert new_ax == ax, "Expected the provided Axes to be used by the decorator"


# Assume validate_shapes and validate_shapes_decorator are already imported
class TestValidateShapes:
    """Test suite for validate_shapes and validate_shapes_decorator"""

    def setUp(self):
        np.random.seed(0)

    def tearDown(self):
        plt.close("all")

    def dummy_function(self, *args, **kwargs):
        """
        A method that demonstrates the use of the validate_shapes_decorator.

        This method wraps another function in the validate_shapes_decorator
        to validate the shapes of y_true and y_probas before returning them.

        Parameters
        ----------
        - y_true: The true labels (1D or 2D array-like).
        - y_probas: The predicted probabilities (1D or 2D array-like).

        Returns
        -------
        - Tuple of y_true and y_probas if shapes are valid.

        """

        @validate_shapes_decorator
        def inner_dummy_function(y_true, y_probas, *args, **kwargs):
            """
            Inner function that simply returns y_true and y_probas.

            This function is decorated to validate its inputs before execution.

            Parameters
            ----------
            - y_true: The true labels (1D or 2D array-like).
            - y_probas: The predicted probabilities (1D or 2D array-like).

            Returns
            -------
            - Tuple of y_true and y_probas.

            """
            return y_true, y_probas

        # Call the inner function with the provided arguments
        return inner_dummy_function(*args, **kwargs)

    # Test case 1: Valid binary case, 1D y_true and y_probas (probability for one class)
    def test_valid_binary_1d(self):
        """Test case: Valid binary case, 1D y_true and y_probas (probability for one class)."""
        y_true = [0, 1, 0, 1]
        y_probas = [0.1, 0.9, 0.2, 0.8]
        try:
            self.dummy_function(y_true, y_probas)
        except ValueError as e:
            pytest.fail(f"Unexpected ValueError: {e!s}")

    # Test case 2: Valid binary case, 1D y_true and 2D y_probas (probabilities for two classes)
    def test_valid_binary_2d(self):
        """Test case: Valid binary case, 1D y_true and 2D y_probas (probabilities for two classes)."""
        y_true = [0, 1, 0, 1]
        y_probas = [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]]
        try:
            self.dummy_function(y_true, y_probas)
        except ValueError as e:
            pytest.fail(f"Unexpected ValueError: {e!s}")

    # Test case 3: Valid multi-class case, 2D y_true and y_probas
    def test_valid_multiclass(self):
        """Test case: Valid multi-class case, 2D y_true and y_probas."""
        y_probas = [[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]]

        y_true = [0, 1, 2]
        try:
            self.dummy_function(y_true, y_probas)
        except ValueError as e:
            pytest.fail(f"Unexpected ValueError: {e!s}")

        y_true_bin = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        try:
            self.dummy_function(y_true_bin, y_probas)
        except ValueError as e:
            pytest.fail(f"Unexpected ValueError: {e!s}")

    # Test case 4: Invalid shapes, mismatch between y_true and y_probas lengths (1D case)
    def test_shape_mismatch_1d(self):
        """Test case: Invalid shapes between y_true and y_probas (should raise ValueError)."""
        y_true = [0, 1, 0]
        y_probas = [0.1, 0.9, 0.2, 0.8]  # Different length
        with pytest.raises(ValueError, match="Shape mismatch"):
            self.dummy_function(y_true, y_probas)

    # Test case 5: Invalid shapes, mismatch between y_true and y_probas dimensions (2D case)
    def test_shape_mismatch_2d(self):
        """Test case: Invalid shapes between y_true and y_probas (should raise ValueError)."""
        y_true = [0, 1, 0]
        y_probas = [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]]  # Different length
        with pytest.raises(ValueError, match="Shape mismatch"):
            self.dummy_function(y_true, y_probas)

    # Test case 6: Invalid class count in y_probas compared to y_true (multiclass case)
    def test_class_count_mismatch(self):
        """Test case: Class count mismatch (should raise ValueError)."""
        y_true = [[1, 0], [0, 1], [1, 0]]  # Two classes
        y_probas = [[0.8, 0.1, 0.1], [0.2, 0.6, 0.2], [0.1, 0.3, 0.6]]  # Three classes
        with pytest.raises(ValueError, match="Number of classes in `y_true`"):
            self.dummy_function(y_true, y_probas)

    # Test case 7: Invalid y_true shape
    def test_invalid_y_true_shape(self):
        """Test case: Invalid y_true shape (should raise ValueError)."""
        y_true = [[[0, 1]]]  # Invalid shape
        y_probas = [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]]
        with pytest.raises(ValueError, match="Invalid shape for `y_true`"):
            self.dummy_function(y_true, y_probas)

    # Test case 8: Decorator test (valid case)
    def test_decorator_valid_case(self):
        """Test case: Decorator creates y_true, y_probas (valid case)."""
        y_true = [0, 1, 0, 1]
        y_probas = [0.1, 0.9, 0.2, 0.8]
        try:
            y_true, y_probas = self.dummy_function(y_true, y_probas)
            assert len(y_true) == len(
                y_probas
            ), "Decorator should have validated the shapes"
        except ValueError as e:
            pytest.fail(f"Unexpected ValueError: {e!s}")

    # Test case 9: Decorator test (invalid case)
    def test_decorator_invalid_case(self):
        """Test case: Decorator with provided y_true, y_probas."""
        y_true = [0, 1, 0]
        y_probas = [0.1, 0.9, 0.2, 0.8]  # Length mismatch
        with pytest.raises(ValueError, match="Shape mismatch"):
            self.dummy_function(y_true, y_probas)


class TestValidateYTrue:
    """Test suite for validate_y_true and validate_y_true_decorator"""

    def setUp(self):
        np.random.seed(0)

    def tearDown(self):
        plt.close("all")

    def dummy_function(self, *args, **kwargs):
        """A dummy function to test the decorator."""

        @validate_y_true_decorator
        def inner_dummy_function(
            y_true, *args, pos_label=None, class_index=None, **kwargs
        ):
            """A dummy function to test the decorator."""
            return y_true  # Simply return y_true after validation

        # Call the inner function with the provided arguments
        return inner_dummy_function(*args, **kwargs)

    # Test case 1: Valid binary case with default pos_label
    def test_valid_binary_default_pos_label(self):
        y_true = [0, 1, 1, 0]
        expected_output = np.array([False, True, True, False])
        result = self.dummy_function(y_true)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 2: Valid binary case with specified pos_label
    def test_valid_binary_specified_pos_label(self):
        y_true = [0, 1, 1, 0]
        expected_output = np.array([True, False, False, True])
        result = self.dummy_function(y_true, pos_label=0)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 3: Valid multi-class case
    def test_valid_multiclass(self):
        y_true = ["class_0", "class_1", "class_2", "class_0"]
        expected_output = np.array(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]]
        )  # One-hot encoded
        result = self.dummy_function(y_true)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 4: Invalid y_true (non-iterable)
    def test_invalid_y_true_non_iterable(self):
        with pytest.raises(
            ValueError,
            match=re.escape("`y_true` must be of type bool, str, numeric, or a mix (object) type."),
        ):
            self.dummy_function(12345)  # Invalid input

    # Test case 5: Invalid y_true (not enough distinct classes)
    def test_invalid_y_true_not_enough_classes(self):
        with pytest.raises(
            ValueError,
            match="`y_true` must contain more than one distinct class.",
        ):
            self.dummy_function([1, 1, 1])  # Only one class

    # Test case 6: Invalid pos_label
    def test_invalid_pos_label(self):
        y_true = [0, 1, 1, 0]
        with pytest.raises(
            ValueError, match="`pos_label` must be one of label classes:"
        ):
            self.dummy_function(y_true, pos_label=2)  # Invalid pos_label

    # Test case 7: Invalid class_index
    def test_invalid_class_index(self):
        y_true = ["class_0", "class_1", "class_2", "class_0"]
        with pytest.raises(
            ValueError,
            match="class_index 5 out of bounds for `y_true`. It must be between 0 and 2.",
        ):
            self.dummy_function(y_true, class_index=5)  # Invalid class index

    # Test case 8: Decorator test (valid case)
    def test_decorator_valid_case(self):
        y_true = [0, 1, 1, 0]
        expected_output = np.array([False, True, True, False])
        result = self.dummy_function(y_true)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 9: Decorator test (invalid case)
    def test_decorator_invalid_case(self):
        with pytest.raises(
            ValueError,
            match=re.escape("`y_true` must be of type bool, str, numeric, or a mix (object) type."),
        ):
            self.dummy_function(12345)  # Invalid input


class TestValidateYProbas:
    """Test suite for validate_y_probas and validate_y_probas_decorator"""

    def setUp(self):
        np.random.seed(0)

    def tearDown(self):
        plt.close("all")

    def dummy_function(self, *args, **kwargs):
        """A dummy function to test the decorator."""

        @validate_y_probas_decorator
        def inner_dummy_function(y_true, y_probas, *args, class_index=None, **kwargs):
            """A dummy function to test the decorator."""
            # This function should do something with y_true and the validated y_probas
            # For testing, we can just return y_probas to see what we get
            return y_probas  # Simply return y_probas after validation

        # Call the inner function with the provided arguments
        return inner_dummy_function(*args, **kwargs)

    # Test case 1: Valid 1D probabilities
    def test_valid_1d_probas(self):
        y_true = [0, 1]
        y_probas = [0.9, 0.1]
        expected_output = np.array([0.9, 0.1])
        result = self.dummy_function(y_true, y_probas)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 2: Valid 2D probabilities with class_index
    def test_valid_2d_probas_with_class_index(self):
        y_true = [0, 1]
        y_probas = [[0.8, 0.2], [0.2, 0.8]]
        expected_output = np.array([0.2, 0.8])  # Class index 1
        result = self.dummy_function(y_true, y_probas, class_index=1)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 3: Valid 2D probabilities without class_index
    def test_valid_2d_probas_without_class_index(self):
        y_true = [0, 1]
        y_probas = [[0.6, 0.4], [0.3, 0.7]]
        expected_output = np.array([[0.6, 0.4], [0.3, 0.7]])
        result = self.dummy_function(y_true, y_probas)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 4: Invalid y_probas (not 1D or 2D)
    def test_invalid_y_probas_shape(self):
        y_true = [0, 1]
        with pytest.raises(
            ValueError, match="`y_probas` must be either a 1D or 2D array."
        ):
            self.dummy_function(y_true, np.random.rand(3, 3, 3))  # Invalid shape

    # Test case 5: Invalid class_index
    def test_invalid_class_index(self):
        y_true = [0, 1]
        y_probas = [[0.8, 0.2], [0.2, 0.8]]
        with pytest.raises(
            ValueError,
            match="class_index 5 out of bounds for `y_probas`. It must be between 0 and 1.",
        ):
            self.dummy_function(y_true, y_probas, class_index=5)  # Invalid class index

    # Test case 6: Decorator test (valid case)
    def test_decorator_valid_case(self):
        y_true = [0, 1]
        y_probas = [[0.9, 0.1], [0.2, 0.8]]
        expected_output = np.array([[0.9, 0.1], [0.2, 0.8]])
        result = self.dummy_function(y_true, y_probas)
        np.testing.assert_array_equal(result, expected_output)

    # Test case 7: Decorator test (invalid case)
    def test_decorator_invalid_case(self):
        y_true = [0, 1]
        with pytest.raises(
            ValueError, match="`y_probas` must be an array of numerical values."
        ):
            self.dummy_function(y_true, "invalid_input")  # Invalid input


class TestValidateYProbasBounds:
    """Test suite for the `validate_y_probas_bounds` function and its decorator"""

    def setUp(self):
        np.random.seed(0)

    def tearDown(self):
        plt.close("all")

    def dummy_function(self, *args, **kwargs):
        """A dummy function to test the decorator"""

        @validate_y_probas_bounds_decorator
        def inner_dummy_function(y_probas, *args, method="minmax", axis=0, **kwargs):
            """Returns the validated y_probas"""
            return y_probas  # Return y_probas after validation

        # Call the inner function with the provided arguments
        return inner_dummy_function(*args, **kwargs)

    # Test case 1: Valid 1D array with scaling
    def test_valid_1d_minmax_scaling(self):
        y_probas = np.array([-0.5, 0.2, 1.5])
        expected_output = np.array([0.0, 0.35, 1.0])
        result = self.dummy_function(y_probas)
        np.testing.assert_array_almost_equal(result, expected_output)

    # Test case 2: Valid 2D array with scaling
    def test_valid_2d_minmax_scaling(self):
        y_probas = np.array([[-5, 0], [0, 0], [10, 15]])
        expected_output = np.array([[0.0, 0.0], [0.333333, 0], [1.0, 1.0]])
        result = self.dummy_function(y_probas)
        np.testing.assert_array_almost_equal(result, expected_output)

    # Test case 3: Valid 1D array with sigmoid scaling
    def test_valid_1d_sigmoid_scaling(self):
        y_probas = np.array([-1, 0, 1])
        expected_output = np.array([0.26894142, 0.5, 0.73105858])
        result = self.dummy_function(y_probas, method="sigmoid")
        np.testing.assert_array_almost_equal(result, expected_output)

    # Test case 4: Valid 2D array with sigmoid scaling
    def test_valid_2d_sigmoid_scaling(self):
        y_probas = np.array([[-5, 0], [10, 15]])
        expected_output = 1 / (1 + np.exp(-y_probas))
        result = self.dummy_function(y_probas, method="sigmoid")
        np.testing.assert_array_almost_equal(result, expected_output)

    # Test case 5: No scaling needed (within bounds)
    def test_no_scaling_needed(self):
        y_probas = np.array([[0.2, 0.5], [0.7, 0.8]])  # Already in [0, 1] range
        expected_output = np.array([[0.2, 0.5], [0.7, 0.8]])
        result = self.dummy_function(y_probas)
        np.testing.assert_array_almost_equal(result, expected_output)

    # Test case 6: Invalid input type
    def test_invalid_input_type(self):
        y_probas = "invalid_input"
        with pytest.raises(
            ValueError, match="`y_probas` must be an array of numerical values."
        ):
            self.dummy_function("invalid_input")


def calibration(y_true, y_probas, **kwargs):
    """`plot_calibration` for one model, called like the other functions"""
    return plot_calibration(y_true, [y_probas], **kwargs)


# Every public function that uses the check
CHECKED = [plot_roc, plot_precision_recall, calibration, decile_table]


class TestTableOfOnlyZeroAndOne:
    """A table of probabilities is accepted, the result of `predict` is not"""

    REFUSED = "holds only two values.*`predict_proba`"

    @pytest.fixture(autouse=True)
    def close_figures(self):
        yield
        plt.close("all")

    @staticmethod
    def tree(load):
        """The true labels, `predict_proba` and `predict` of a default tree"""
        X, X_test, y, y_test = train_test_split(*load(return_X_y=True), random_state=0)
        model = DecisionTreeClassifier(random_state=0).fit(X, y)
        table = model.predict_proba(X_test)
        assert np.array_equal(np.unique(table), [0, 1])
        return y_test, table, model.predict(X_test)

    # The curves of a tree are those of scikit-learn, for two and three classes
    @pytest.mark.parametrize("load", [load_breast_cancer, load_iris])
    def test_roc_of_a_tree(self, load):
        y_true, table, _ = self.tree(load)
        lines = plot_roc(y_true, table).get_lines()
        for i, y_score in enumerate(table.T):
            fpr, tpr, _ = roc_curve(y_true == i, y_score)
            np.testing.assert_allclose(lines[i].get_xdata(), fpr)
            np.testing.assert_allclose(lines[i].get_ydata(), tpr)
            area = auc(lines[i].get_xdata(), lines[i].get_ydata())
            assert area == pytest.approx(roc_auc_score(y_true == i, y_score))

    @pytest.mark.parametrize("load", [load_breast_cancer, load_iris])
    def test_precision_recall_of_a_tree(self, load):
        y_true, table, _ = self.tree(load)
        lines = plot_precision_recall(y_true, table).get_lines()
        for i, y_score in enumerate(table.T):
            precision, recall, _ = precision_recall_curve(y_true == i, y_score)
            area = auc(lines[i].get_xdata(), lines[i].get_ydata())
            assert area == pytest.approx(auc(recall, precision))

    # class_index takes one column out of the table: it is still a table
    @pytest.mark.parametrize("load", [load_breast_cancer, load_iris])
    @pytest.mark.parametrize("function", CHECKED)
    def test_one_class_of_the_table(self, function, load):
        y_true, table, _ = self.tree(load)
        function(y_true, table, class_index=1)

    def test_calibration_of_a_tree(self):
        y_true, table, _ = self.tree(load_iris)
        calibration(y_true, table)

    # decile_table takes class_index=1 when nothing is said
    def test_decile_table_of_a_tree(self):
        y_true, table, _ = self.tree(load_breast_cancer)
        deciles = decile_table(y_true, table)
        assert deciles["cnt_resp"].sum() == y_true.sum()
        assert deciles["prob_max"].iloc[0] == 1
        assert deciles["prob_min"].iloc[-1] == 0

    @pytest.mark.parametrize("function", CHECKED)
    @pytest.mark.parametrize("shape", [(-1,), (-1, 1)])
    @pytest.mark.parametrize("dtype", [int, float])
    def test_one_column_is_refused(self, function, shape, dtype):
        y_true, _, labels = self.tree(load_breast_cancer)
        with pytest.raises(ValueError, match=self.REFUSED):
            function(y_true, labels.reshape(shape).astype(dtype))

    # A model that was trained on one-hot labels: `predict` gives a table too
    @pytest.mark.parametrize("function", CHECKED)
    @pytest.mark.parametrize(
        "model",
        [
            OneVsRestClassifier(LogisticRegression()),
            RandomForestClassifier(n_estimators=5, random_state=0),
        ],
        ids=lambda model: type(model).__name__,
    )
    def test_table_of_predict_is_refused(self, function, model):
        X, y = load_iris(return_X_y=True)
        labels = model.fit(X, label_binarize(y, classes=[0, 1, 2])).predict(X)
        assert labels.shape == (len(y), 3)
        with pytest.raises(ValueError, match=self.REFUSED):
            function(y, labels)

    # The table is asked, not its column: here class 1 was never predicted
    def test_class_index_does_not_hide_labels(self):
        with pytest.raises(ValueError, match=self.REFUSED):
            validate_inputs([0, 1, 2], [[1, 0, 0], [0, 0, 1], [0, 0, 1]], class_index=1)

    # Scores that are 0 and 1 only after they were scaled
    def test_scaled_table(self):
        scores = np.array([[3.0, -3.0], [-3.0, 3.0], [3.0, -3.0]])
        y_true = [0, 1, 1]
        expected = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        np.testing.assert_array_equal(validate_inputs(y_true, scores)[1], expected)

    def test_scaled_class_of_the_table(self):
        scores = np.array([[3.0, -3.0, 0.0], [-3.0, 3.0, 1.0], [3.0, -3.0, 2.0]])
        result = validate_inputs([0, 1, 2], scores, class_index=1)[1]
        np.testing.assert_array_equal(result, [0.0, 1.0, 0.0])

    @pytest.mark.parametrize(
        "labels", [[-1, 1, 1], [1, 2, 2], [[1, -1], [-1, 1], [-1, 1]]]
    )
    def test_scaled_labels_are_refused(self, labels):
        with pytest.raises(ValueError, match=self.REFUSED):
            validate_inputs([0, 1, 1], labels)


def _has_the_check(function):
    """Tell whether `validate_plotting_kwargs_decorator` is around a function."""
    wrapper = validate_plotting_kwargs_decorator(lambda: None)
    while function is not None:
        if getattr(function, "__code__", None) is wrapper.__code__:
            return True
        function = getattr(function, "__wrapped__", None)
    return False


# Every public plot with the check, also one that is added later. A plot may
# refuse an unknown option in its own way instead.
PLOTS = {
    f"{module.__name__.rpartition('.')[2]}.{name}": getattr(module, name)
    for module in (api, kds)
    for name in dir(module)
    if _has_the_check(getattr(module, name))
}


@pytest.fixture(name="data", scope="module")
def _data():
    """The arguments that each plot needs."""
    X, y = load_iris(return_X_y=True)
    model = LogisticRegression(max_iter=500).fit(X, y)
    p, pca = model.predict_proba(X), PCA().fit(X)
    binary = (y == 1, p[:, 1])
    return {
        "api.plot_calibration": (y, [p]),
        "api.plot_classifier_eval": (y, y),
        "api.plot_confusion_matrix": (y, y),
        "api.plot_elbow": (KMeans(n_init=1, random_state=0), X),
        "api.plot_feature_importances": (model,),
        "api.plot_learning_curve": (model, X, y),
        "api.plot_pca_2d_projection": (pca, X, y),
        "api.plot_pca_component_variance": (pca,),
        "api.plot_precision_recall": (y, p),
        "api.plot_residuals_distribution": (X[:, 0], X[:, 1]),
        "api.plot_roc": (y, p),
        "api.plot_silhouette": (X, y),
        "kds.plot_cumulative_gain": binary,
        "kds.plot_ks_statistic": binary,
        "kds.plot_lift": binary,
        "kds.plot_lift_decile_wise": binary,
        "kds.report": binary,
    }


# The options of the two decorators, each with its default. The first line is
# for the figure, the others are for saving; get_path reads the last ones.
SHARED_OPTIONS = {
    **{"ax": None, "fig": None, "figsize": None, "plot_style": None},
    **{"nrows": 1, "ncols": 1},
    **{"show_fig": True, "save_fig": False, "save_fig_filename": ""},
    **{"overwrite": True, "add_timestamp": False, "verbose": False},
    **{"file_path": None, "subfolder": None, "ext": None},
}


# Documented as deprecated, and nothing reads it any more: it is told.
GONE = {"kds.report": {"labels"}}


def _documented_options(function):
    """Read the names below "Parameters" and "Other Parameters"."""
    text = inspect.getdoc(function).partition("\nReturns\n---")[0]
    parameters = text.partition("\nParameters\n---")[2]
    lines = re.findall(r"^(\w+(?:, \w+)*) ?:", parameters, re.MULTILINE)
    return {name for line in lines for name in line.split(", ")}


def _told(warned):
    """Return the messages about unknown options."""
    return [str(w.message) for w in warned if "no such option" in str(w.message)]


class TestUnknownOption:
    """An option that a plot does not know is told."""

    @pytest.fixture(autouse=True)
    def close(self):
        """Close every figure."""
        plt.close("all")
        yield
        plt.close("all")

    def test_the_search_finds_the_plots(self, data):
        """The next tests run for every public plot."""
        assert set(data) <= set(PLOTS)

    @pytest.mark.parametrize("name", sorted(PLOTS))
    def test_every_plot_tells_it(self, name):
        """The check comes first, so the call needs no data."""
        with pytest.warns(UserWarning, match="ignores 'no_such_option'"):
            with pytest.raises((TypeError, ValueError)):
                PLOTS[name](no_such_option=1)

    @pytest.mark.parametrize("name", sorted(PLOTS))
    def test_every_documented_option_is_known(self, name, data):
        """All of them in one call, each with its default, tell nothing."""
        plot, arguments = PLOTS[name], data.get(name, ())
        own = inspect.signature(plot).parameters
        optional = {
            option: parameter.default
            for option, parameter in list(own.items())[len(arguments) :]
            if parameter.default is not inspect.Parameter.empty
        }
        needed = set(own) - set(optional)
        defaults = {**SHARED_OPTIONS, **optional}
        documented = _documented_options(plot) - needed - GONE.get(name, set())
        given = {option: defaults[option] for option in documented}
        assert {"ax", "save_fig", "title_fontsize"} <= set(given)
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            if arguments:
                plot(*arguments, **given)
            else:  # A new plot: the check comes before it misses its data
                with pytest.raises((TypeError, ValueError)):
                    plot(**given)
        assert _told(warned) == []

    @pytest.mark.parametrize("name", sorted(PLOTS))
    def test_shared_options_are_known(self, name):
        """Also those that only `get_path` documents."""
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            with pytest.raises((TypeError, ValueError)):
                PLOTS[name](**SHARED_OPTIONS)
        assert _told(warned) == []

    def test_the_whole_message(self, data):
        """It names the plot, the option and the nearest name."""
        with pytest.warns(UserWarning) as warned:
            plot_roc(*data["api.plot_roc"], show_fig=False, clas_index=1)
        assert _told(warned) == [
            "plot_roc ignores 'clas_index': it has no such option, so the plot is "
            "drawn as if it were not passed. Did you mean 'class_index'?"
        ]

    @pytest.mark.parametrize(
        ("option", "hint"),
        [
            ("Figsize", "Did you mean 'figsize'?"),
            ("save_fg", "Did you mean 'save_fig'?"),
            ("filepath", "Did you mean 'file_path'?"),
            ("plot_mcro", "Did you mean 'plot_micro' or 'plot_macro'?"),
            # Nothing is near: no hint is better than a wrong one
            ("color", "not passed."),
            ("pos_label", "not passed."),
        ],
    )
    def test_the_hint(self, data, option, hint):
        """The options of both decorators are offered too."""
        with pytest.warns(UserWarning) as warned:
            plot_roc(*data["api.plot_roc"], show_fig=False, **{option: 1})
        (message,) = _told(warned)
        assert message.endswith(hint)

    def test_each_option_is_told(self, data):
        """In the order of the call. A name of the machinery is no option."""
        wrong = {"title_size": 9, "func": 1, "params": 1, "kwargs": {}, "args": ()}
        with pytest.warns(UserWarning) as warned:
            plot_roc(*data["api.plot_roc"], show_fig=False, **wrong)
        assert [message.split("'")[1] for message in _told(warned)] == list(wrong)

    @pytest.mark.parametrize("name", ["api.plot_roc", "kds.plot_lift"])
    def test_it_names_the_line_of_the_caller(self, name, data):
        """Python shows a warning once for a line: it must be the user's line."""
        with pytest.warns(UserWarning, match="no_such_option") as warned:
            PLOTS[name](*data[name], show_fig=False, no_such_option=1)
        assert [w.filename for w in warned] == [__file__]

    def test_the_plot_stays_the_same(self, data):
        """The option is told and changes nothing."""
        expected = plot_roc(*data["api.plot_roc"], show_fig=False)
        with pytest.warns(UserWarning, match="clas_index"):
            ax = plot_roc(*data["api.plot_roc"], show_fig=False, clas_index=1)
        assert ax is not expected
        assert len(ax.lines) == len(expected.lines) > 1
        for line, other in zip(ax.lines, expected.lines):
            np.testing.assert_array_equal(line.get_xydata(), other.get_xydata())

    def test_no_figure_is_left_when_warnings_are_errors(self, data):
        """The check comes before the figure is made."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning, match="clas_index"):
                plot_roc(*data["api.plot_roc"], clas_index=1)
        assert plt.get_fignums() == []

    def test_a_dictionary_for_matplotlib_is_not_opened(self):
        """What is inside an option belongs to Matplotlib."""

        @validate_plotting_kwargs_decorator
        def plot(text_kws=None, **kwargs):
            return text_kws

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert plot(text_kws={"no_such_option": 1}) == {"no_such_option": 1}


class TestOneClassOfTwoForLabelsAndScores:
    """With two classes, the labels and the scores are those of the same class."""

    LABELS = ([0, 1], [1, 2], [-1, 1], [False, True], ["no", "yes"])

    @pytest.fixture
    def two(self):
        """Return 0 or 1 for each row, and the table of a model for classes of unequal size."""
        rng = np.random.default_rng(0)
        y = (rng.random(400) < 0.3).astype(int)
        score = 1 / (1 + np.exp(-rng.normal(2.0 * y - 1)))
        return y, np.column_stack([1 - score, score])

    @staticmethod
    def areas(plot, *args, **options):
        """Return the name and the area of both curves, and the points of the first."""
        plt.close("all")
        lines = plot(*args, **options).get_lines()[:2]
        names = [re.match(r"(.+) \(area = ([\d.]+)", line.get_label()).groups() for line in lines]
        return names, lines[0].get_xydata()

    @staticmethod
    def best(y, score):
        """Return the KS of the deciles and the number of responders, without `kds`."""
        rows = np.array_split(np.asarray(y)[np.argsort(-score, kind="stable")], 10)
        hit = np.cumsum([r.sum() for r in rows]) / np.sum(y)
        miss = np.cumsum([(~r).sum() for r in rows]) / np.sum(~y)
        return 100 * np.max(hit - miss), np.sum(y)

    def check(self, table, is_class, score):
        ks, size = self.best(is_class, score)
        assert ks > 50  # a good model, and not its mirror
        assert table.KS.max() == pytest.approx(ks, abs=1e-4)
        assert table.cnt_resp.sum() == size

    @pytest.mark.parametrize("labels", LABELS, ids=str)
    def test_class_index_is_ignored_by_the_roc_plot(self, two, labels):
        y, table = two
        area = roc_auc_score(y, table[:, 1])
        want = [(f"Class {name}", f"{area:.4f}") for name in labels]
        given = np.array(labels)[y]
        for options in ({}, {"class_index": 0}, {"class_index": 1}):
            found, points = self.areas(plot_roc, given, table, **options)
            assert found == want
            fpr, tpr, _ = roc_curve(y == 0, table[:, 0])
            np.testing.assert_allclose(points, np.column_stack([fpr, tpr]))

    @pytest.mark.parametrize("labels", LABELS, ids=str)
    def test_class_index_is_ignored_by_the_precision_recall_plot(self, two, labels):
        y, table = two
        want = []
        for number, name in enumerate(labels):
            precision, recall, _ = precision_recall_curve(y == number, table[:, number])
            want.append((f"Class {name}", f"{auc(recall, precision):.4f}"))
        given = np.array(labels)[y]
        for options in ({}, {"class_index": 0}, {"class_index": 1}):
            assert self.areas(plot_precision_recall, given, table, **options)[0] == want

    @pytest.mark.parametrize("plot", [plot_roc, plot_precision_recall])
    def test_class_index_is_ignored_for_each_form_of_the_input(self, two, plot):
        y, table = two
        one_hot = np.eye(2, dtype=int)[y]
        for given in ((y, table), (one_hot, table), (y, table[:, 1]), (list(y), table.tolist())):
            want, points = self.areas(plot, *given)
            for number in (0, np.int64(0), 1):
                found, moved = self.areas(plot, *given, class_index=number)
                assert found == want
                np.testing.assert_allclose(moved, points)
        # A table of one column has only the place 0
        assert self.areas(plot, y, table[:, 1:], class_index=0)[0] == want

    @pytest.mark.parametrize("plot", [plot_roc, plot_precision_recall, decile_table])
    def test_a_number_outside_of_two_classes_is_refused(self, two, plot):
        for number in (2, -1):
            with pytest.raises(ValueError, match="class_index .* out of bounds"):
                plot(*two, class_index=number)

    @pytest.mark.parametrize("labels", LABELS, ids=str)
    def test_decile_table_of_both_columns(self, two, labels):
        y, table = two
        given = np.array(labels)[y]
        for number, name in enumerate(labels):
            by_index = decile_table(given, table, class_index=number)
            self.check(by_index, y == number, table[:, number])
            # The label counts more than the place, which is 1 when nobody gives it
            for options in ({}, {"class_index": 0}, {"class_index": 1}):
                found = decile_table(given, table, pos_label=name, **options)
                assert found.equals(by_index)
        assert decile_table(given, table).equals(by_index)

    def test_decile_table_of_one_column(self, two):
        """One column is that of the positive class."""
        y, table = two
        words = np.array(["no", "yes"])[y]
        for options in ({}, {"class_index": 1}, {"pos_label": "yes"}, {"pos_label": "yes", "class_index": 0}):
            self.check(decile_table(words, table[:, 1], **options), y == 1, table[:, 1])
        for options in ({}, {"class_index": 0}, {"class_index": 1}):
            found = decile_table(words, table[:, 0], pos_label="no", **options)
            self.check(found, y == 0, table[:, 0])
        # A table of one column has only the place 0
        for options in ({}, {"pos_label": "yes"}):
            found = decile_table(words, table[:, 1:], class_index=0, **options)
            self.check(found, y == 1, table[:, 1])

    def test_true_and_false_are_places_too(self, two):
        """As a place, False is 0: it is also the first of the labels False and True."""
        y, table = two
        for number in (False, True):
            found = decile_table(y == 1, table, class_index=number)
            self.check(found, y == number, table[:, int(number)])
            assert self.areas(plot_roc, y, table, class_index=number)[0] == self.areas(plot_roc, y, table)[0]

    def test_an_unknown_label_is_refused(self, two):
        for scores in (two[1], two[1][:, 1]):
            with pytest.raises(ValueError, match="`pos_label` must be one of label classes"):
                decile_table(two[0], scores, pos_label="maybe")

    def test_one_column_and_the_first_of_two_classes_is_an_error(self, two):
        y, table = two
        words = np.array(["no", "yes"])[y]
        for column in (table[:, 1], table[:, 0]):
            with pytest.raises(ValueError, match="both columns, or say `pos_label='no'`"):
                decile_table(words, column, class_index=0)
        with pytest.raises(ValueError, match="`pos_label=0`"):
            kds.plot_ks_statistic(y, table[:, 1], class_index=0)

    def test_the_decile_plots_follow_the_table(self, two):
        y, table = two
        for plot in (kds.plot_lift, kds.plot_lift_decile_wise, kds.plot_cumulative_gain, kds.plot_ks_statistic):
            for options in ({"class_index": 0}, {"pos_label": 0}):
                drawn = []
                for args in ((y, table, options), (y == 0, table[:, 0], {})):
                    plt.close("all")
                    ax = plot(*args[:2], **args[2])
                    drawn.append([line.get_ydata() for line in ax.get_lines()])
                assert len(drawn[0]) == len(drawn[1]) > 0
                for found, want in zip(*drawn):
                    np.testing.assert_allclose(np.asarray(found, float), np.asarray(want, float))

    @pytest.mark.parametrize("pos_label", [None, 0, 1])
    @pytest.mark.parametrize("class_index", [None, 0, 1])
    def test_the_calibration_plot_is_not_turned(self, two, pos_label, class_index):
        """It takes its columns from `validate_inputs`, and names them itself."""
        y, table = two
        options = {"pos_label": pos_label, "class_index": class_index, "strategy": "uniform"}
        plt.close("all")
        lines = plot_calibration(y, [table], to_plot_class_index=None, **options).get_lines()[:2]
        assert sorted(line.get_label() for line in lines) == ["Class 0, Clf_1", "Class 1, Clf_1"]
        for line in lines:
            number = int(line.get_label()[len("Class ")])
            share, mean = calibration_curve(y == number, table[:, number], n_bins=10, strategy="uniform")
            np.testing.assert_allclose(line.get_xydata(), np.column_stack([mean, share]))

    def test_validate_inputs(self, two):
        y, table = two
        for number in (0, 1):
            for options in ({"class_index": number}, {"class_index": 1 - number, "pos_label": number}):
                labels, scores = validate_inputs(y, table, **options)
                np.testing.assert_array_equal(labels, y == number)
                np.testing.assert_array_equal(scores, table[:, number])
        labels, scores = validate_inputs(y, table)  # without a place: the whole table
        np.testing.assert_array_equal(scores, table)
        # One column with its own labels: the first class of many, or of two
        labels, scores = validate_inputs(y, table[:, 1], class_index=0)
        np.testing.assert_array_equal(labels, y == 1)
        np.testing.assert_array_equal(scores, table[:, 1])

    def test_three_classes_are_as_before(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 3, 300)
        table = rng.dirichlet(np.ones(3), 300) + 0.6 * np.eye(3)[y]
        table /= table.sum(axis=1, keepdims=True)
        for number in range(3):
            self.check(decile_table(y, table, class_index=number), y == number, table[:, number])
            area = roc_auc_score(y == number, table[:, number])
            found = self.areas(plot_roc, y, table, class_index=number)[0]
            assert found == [(f"{word} {number}", f"{area:.4f}") for word in ("Not", "Class")]
