# Only the TextWorld variant is vendored here.  The upstream AI2-THOR variants
# (``AlfredThorEnv``, ``AlfredHybrid``) are not used by this project and are not
# part of this release; install upstream ``alfworld`` if you need them.
def get_environment(env_type):
    if env_type == 'AlfredTWEnv':
        from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
        return AlfredTWEnv
    else:
        raise NotImplementedError(f"Environment {env_type} is not implemented.")
