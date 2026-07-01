import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from django.contrib.auth.models import User
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from student_evaluation.DecisionTree import DecisionTree
from student_evaluation.RandomForest import RandomForest
from student_evaluation.TrainTest import load_training_data
from student_evaluation.models import Profile


PROFILE_POST_DATA = {
    'Name': 'Test Student',
    'College_ID': 'A100',
    'Nationality': '1',
    'Marital_Status': '1',
    'Application_Order': '1',
    'Application_Mode': '1',
    'Course': '1',
    'Attendance': '1',
    'Previous_qualification': '1',
    'Father_Qualification': '1',
    'Mother_Qualification': '1',
    'Father_Occupation': '1',
    'Mother_Occupation': '1',
    'Displaced': '1',
    'Educational_Special_Needs': '0',
    'Debtor': '0',
    'Tuition_fees_up_to_date': '1',
    'Gender': '1',
    'Scholarship_Holder': '1',
    'Age_at_enrollment': '19',
    'International': '0',
    'Curricular_units_1st_sem_credited': '0',
    'Curricular_units_1st_sem_enrolled': '6',
    'Curricular_units_1st_sem_evaluations': '6',
    'Curricular_units_1st_sem_approved': '6',
    'Curricular_units_1st_sem_grade': '14.5',
    'Curricular_units_1st_sem_without_evaluations': '0',
    'Curricular_units_2nd_sem_credited': '0',
    'Curricular_units_2nd_sem_enrolled': '6',
    'Curricular_units_2nd_sem_evaluations': '6',
    'Curricular_units_2nd_sem_approved': '6',
    'Curricular_units_2nd_sem_grade': '13.75',
    'Curricular_units_2nd_sem_without_evaluations': '0',
    'Unemployment_Rate': '13.9',
    'Inflation_Rate': '-0.3',
    'GDP': '0.79',
}


class StudentEvaluationFlowTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username='student', password='testpass123')

    def test_index_and_form_require_authentication(self):
        index_response = self.client.get(reverse('index_view'))
        form_response = self.client.get(reverse('form'))

        self.assertRedirects(index_response, f"{reverse('login_view')}?next={reverse('index_view')}")
        self.assertRedirects(form_response, f"{reverse('login_view')}?next={reverse('form')}")

    def test_register_requires_matching_passwords(self):
        response = self.client.post(
            reverse('register_view'),
            {
                'username': 'newstudent',
                'password1': 'password123',
                'password2': 'different-password',
            },
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(username='newstudent').exists())
        self.assertContains(response, 'Passwords do not match.')

    def test_login_invalid_credentials_stays_on_login_page(self):
        response = self.client.post(
            reverse('login_view'),
            {
                'username': 'student',
                'password': 'wrong-password',
            },
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Type correct credentials.')
        self.assertFalse(response.context['user'].is_authenticated)

    @patch('student_evaluation.models.load_prediction_model')
    def test_authenticated_form_creates_and_updates_single_profile(self, mock_load_model):
        mock_model = Mock()
        mock_model.predict.return_value = [0]
        mock_load_model.return_value = mock_model

        self.client.login(username='student', password='testpass123')

        create_response = self.client.post(reverse('form'), PROFILE_POST_DATA, follow=True)
        self.assertEqual(create_response.status_code, 200)
        self.assertEqual(Profile.objects.filter(user=self.user).count(), 1)

        profile = Profile.objects.get(user=self.user)
        self.assertEqual(profile.predictions, 'Dropout')
        self.assertEqual(profile.Curricular_units_1st_sem_grade, 14.5)
        self.assertEqual(profile.Inflation_Rate, -0.3)

        updated_data = PROFILE_POST_DATA.copy()
        updated_data['Name'] = 'Updated Student'
        updated_data['College_ID'] = 'A101'
        mock_model.predict.return_value = ['Graduate']

        update_response = self.client.post(reverse('form'), updated_data, follow=True)
        self.assertEqual(update_response.status_code, 200)
        self.assertEqual(Profile.objects.filter(user=self.user).count(), 1)

        profile.refresh_from_db()
        self.assertEqual(profile.Name, 'Updated Student')
        self.assertEqual(profile.College_ID, 'A101')
        self.assertEqual(profile.predictions, 'Graduate')


class MachineLearningTests(SimpleTestCase):
    def test_decision_tree_handles_constant_feature_data(self):
        X = np.zeros((4, 2))
        y = np.array([0, 1, 1, 0])

        tree = DecisionTree(max_depth=5)
        tree.fit(X, y)

        predictions = tree.predict(X)

        self.assertEqual(predictions.shape, y.shape)
        self.assertTrue(set(predictions).issubset({0, 1}))

    def test_random_forest_can_fit_small_multiclass_dataset(self):
        X = np.array([
            [1, 10],
            [1, 11],
            [2, 20],
            [2, 21],
            [3, 30],
            [3, 31],
        ])
        y = np.array([0, 0, 1, 1, 2, 2])

        forest = RandomForest(n_trees=5, max_depth=4)
        forest.fit(X, y)
        predictions = forest.predict(X)

        self.assertEqual(predictions.shape, y.shape)
        self.assertTrue(set(predictions).issubset({0, 1, 2}))

    def test_load_training_data_maps_expected_targets(self):
        with TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / 'dataset.csv'
            with dataset_path.open('w', newline='') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(['FeatureA', 'FeatureB', 'Target'])
                writer.writerow([1, 10, 'Dropout'])
                writer.writerow([2, 20, 'Enrolled'])
                writer.writerow([3, 30, 'Graduate'])

            X, y = load_training_data(dataset_path)

        self.assertEqual(X.shape, (3, 2))
        self.assertTrue(np.array_equal(y, np.array([0, 1, 2])))

    def test_load_training_data_rejects_unknown_targets(self):
        with TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / 'dataset.csv'
            with dataset_path.open('w', newline='') as csv_file:
                writer = csv.writer(csv_file)
                writer.writerow(['FeatureA', 'FeatureB', 'Target'])
                writer.writerow([1, 10, 'UnexpectedLabel'])

            with self.assertRaisesMessage(
                ValueError,
                "The dataset contains unexpected values in the 'Target' column.",
            ):
                load_training_data(dataset_path)
