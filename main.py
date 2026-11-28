from behaviour import *
from player import *
from party import *

parser = argparse.ArgumentParser(description='A3C')
parser.add_argument('--seed', type=int, default=42,
                    help='random seed')
parser.add_argument('--model_path', type=str, default='./models/',
                    help='path to load trained model')
args = parser.parse_args()
torch.manual_seed(args.seed)
state_space = 245
action_space = 5
model = ActorCritic(state_space, action_space)
model.load_state_dict(torch.load(args.model_path+f"/{1}"))
blue_behaviour = model_behaviour(model)
red_behaviour = model_behaviour(model)
player_blue = player('Blue Team', blue_behaviour)
player_red = player('Nabin', red_behaviour)
game = party(player_blue, player_red, model, args)
game.start()