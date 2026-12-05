import unittest

from ...externals._visualkeras.utils import (
    fade_color,
    get_keys_by_value,
    get_rgba_tuple,
    resolve_style,
    self_multiply,
)


class UtilMethods(unittest.TestCase):
    def test_get_keys_by_value(self):
        d = {"a": 1, "aa": 1, "b": 2}

        self.assertEqual(list(get_keys_by_value(d, 1)), ["a", "aa"])
        self.assertEqual(list(get_keys_by_value(d, 2)), ["b"])
        self.assertEqual(list(get_keys_by_value(d, 99)), [])

    def test_self_multiply(self):
        x = self_multiply((None, 1, 2, 3))
        self.assertEqual(x, 6)

        x = self_multiply((None,))
        self.assertEqual(x, 0)

        x = self_multiply((44,))
        self.assertEqual(x, 44)

        x = self_multiply((44, None))
        self.assertEqual(x, 44)

        x = self_multiply((0,))
        self.assertEqual(x, 0)

        x = self_multiply((None, 0))
        self.assertEqual(x, 0)

        # Every unknown dimension is left out, not only the first one.
        x = self_multiply((None, None, 3))
        self.assertEqual(x, 3)

    def test_get_rgba_tuples_by_name(self):
        x = get_rgba_tuple("red")
        y = (255, 0, 0, 255)
        self.assertEqual(x, y)

    def test_get_rgba_tuples_by_str(self):
        x = get_rgba_tuple("rgb(1, 2, 3)")
        y = (1, 2, 3, 255)
        self.assertEqual(x, y)

    def test_get_rgba_tuples_by_hex_str(self):
        x = get_rgba_tuple("#010203")
        y = (1, 2, 3, 255)
        self.assertEqual(x, y)

        x = get_rgba_tuple("#01020304")
        y = (1, 2, 3, 4)
        self.assertEqual(x, y)

    def test_get_rgba_tuples_by_percent(self):
        x = get_rgba_tuple("rgb(100%, 50%, 0%)")
        y = (255, 128, 0, 255)
        self.assertEqual(x, y)

    def test_get_rgba_tuples_by_tuples(self):
        x = get_rgba_tuple((100, 50, 0))
        y = (100, 50, 0, 255)
        self.assertEqual(x, y)

        x = get_rgba_tuple((100, 50, 0, 44))
        y = (100, 50, 0, 44)
        self.assertEqual(x, y)

    def test_get_rgba_tuples_by_int(self):
        x = get_rgba_tuple(0x010203)
        y = (1, 2, 3, 0)
        self.assertEqual(x, y)

        x = get_rgba_tuple(0x01020304)
        y = (2, 3, 4, 1)
        self.assertEqual(x, y)

    def test_fade_color(self):
        self.assertEqual(fade_color((0, 10, 30, 200), 20), (0, 0, 10, 200))


if __name__ == "__main__":
    unittest.main()


def test_fade_color_stays_in_range():
    assert fade_color((250, 10, 128, 200), -40) == (255, 50, 168, 200)
    assert fade_color((5, 10, 128, 200), 40) == (0, 0, 88, 200)


def test_resolve_style_follows_the_class_hierarchy():
    # The ``styles`` option resolves base-class rules first, then subclass
    # rules, so a subclass entry wins and a base entry still applies.
    class Base:
        name = "layer"

    class Child(Base):
        pass

    assert resolve_style(Child(), "layer", {Base: {"fill": "red"}}, {"fill": "grey"})["fill"] == "red"
    both = {Base: {"fill": "red"}, Child: {"fill": "blue"}}
    assert resolve_style(Child(), "layer", both, {"fill": "grey"})["fill"] == "blue"
    assert resolve_style(Child(), "layer", {}, {"fill": "grey"})["fill"] == "grey"
