system={
    'actions':
    [
        {
            'action_name': 'AE-dev',
            'no_compute': False,
            'strict_version_checks': False,
            'debug': False,
            'save_frequency': 100,
            'ngpu': 2,
            'data': "data/MassBay/",
            'tasks':
            [
                # {
                #     'task_name': 'CNNAE-dev',
                #     'task_parameters': {}, # will scan over these if not empty
                #     'task_type': 'runners.train',
                #     'run_parameters': {
                #         'model': 'models.simple_cnn',
                #         'model_parameters': {
                #             'n_layers': 0,
                #             'batch_size': 24,  # rescale by ngpu to keep same batch size and save CPU bandwidth
                #             'cnn_channels': 10,
                #             'latent_channels': 120,
                #             'lr': 0.01,
                #             'it': 4000,
                #         },
                #     },
                # },
                *[{
                    'task_name': f'CNNAE-dev-{act}',
                    'task_parameters': {}, # will scan over these if not empty
                    'task_type': 'runners.train',
                    'run_parameters': {
                        'model': 'models.simple_cnn',
                        'model_parameters': {
                            'n_layers': 1, #3,
                            'batch_size': 24 // 2,  # rescale by ngpu to keep same batch size and save CPU bandwidth
                            'latent_channels': 120,
                            'cnn_channels': 60,
                            'act': act,
                            'lr': 5e-4,
                            'it': 36000,
                        },
                        'loader_parameters': {'num_workers': 16},
                    }
                } for act in ['relu','sine']]
                # *[{
                #     'task_name': f'SumAE-dev-{act}-test',
                #     'task_parameters': {}, # will scan over these if not empty
                #     'task_type': 'runners.train',
                #     'run_parameters': {
                #         'model': 'models.simple_sum',
                #         'test_only': True,
                #         'load_from': 'run/v-0.0.174a-3-AE-dev/0-SumAE-dev/0/ckpt/epoch=2117-step=36000.ckpt',
                #         'loader_parameters': {'num_workers': 16},
                #     }
                # } for act in ['relu']]
            ]
        },
     ]
}