system={
    'actions':
    [
        {
            'action_name': 'AE-dev-2gpu-control',
            'no_compute': False,
            'strict_version_checks': False,
            'save_frequency': 100,
            'ngpu': 1,
            'data': "data/MassBay/",
            'tasks':
            [
                    {
                    'task_name': 'SumAE-dev',
                    'task_parameters': {}, # will scan over these if not empty
                    'task_type': 'runners.train',
                    'run_parameters': {
                        'model': 'models.simple_sum',
                        'model_parameters': {},
                    }
                }
            ]
        },
     ]
}