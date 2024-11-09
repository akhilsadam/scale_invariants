system={
    'actions':
    [
        {
            'action_name': 'AE-dev',
            'no_compute': False,
            'strict_version_checks': False,
            'save_frequency': 100,
            'ngpu': 4,
            'data': "data/MassBay/",
            'tasks':
            [
                    {
                    'task_name': 'SumAE-dev',
                    'task_parameters': {}, # will scan over these if not empty
                    'task_type': 'runners.train',
                    'run_parameters': {
                        'model': 'models.simple_sum',
                        'model_parameters': {
                            'n_layers': 2,
                            'batch_size': 48 // 4,  # rescale by ngpu to keep same batch size and save CPU bandwidth
                            'latent_channels': 120,
                        },
                    }
                }
            ]
        },
     ]
}