system={
    'actions':
    [
        {
            'action_name': 'AE-dev',
            'no_compute': False,
            'strict_version_checks': False,
            'debug': False,
            'save_frequency': 100,
            'ngpu': 1,
            'data': "data/MassBay/",
            'tasks':
            [
                {
                    'task_name': 'CNNAE-dev',
                    'task_parameters': {}, # will scan over these if not empty
                    'task_type': 'runners.train',
                    'run_parameters': {
                        'model': 'models.simple_cnn',
                        'model_parameters': {
                            'n_layers': 0,
                            'batch_size': 24,  # rescale by ngpu to keep same batch size and save CPU bandwidth
                            'cnn_channels': 10,
                            'latent_channels': 120,
                            'lr': 0.01,
                            'it': 4000,
                        },
                    },
                },
                {
                    'task_name': 'SumAE-dev',
                    'task_parameters': {}, # will scan over these if not empty
                    'task_type': 'runners.train',
                    'run_parameters': {
                        'model': 'models.simple_sum',
                        'model_parameters': {
                            'n_layers': 0,
                            'batch_size': 24,  # rescale by ngpu to keep same batch size and save CPU bandwidth
                            'latent_channels': 120,
                            'lr': 0.01,
                            'it': 4000,
                        },
                    }
                    
                }
            ]
        },
     ]
}