import numpy as np
import pytest

from knee_sae.study import images_of_grades


def test_images_of_grades_rejects_a_slice_of_grade_sorted_data():
    labels = np.repeat(np.arange(5), [20, 10, 10, 5, 2])
    assert len(images_of_grades(labels)) == 47
    assert images_of_grades(labels, (1, 2)).tolist() == list(range(20, 40))
    with pytest.raises(ValueError, match="1, 2, 3, 4"):
        images_of_grades(labels[:15])
