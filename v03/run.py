import torch
import torch.nn as nn
import model_v03 as md
import tokeniser as t
import parser
import validation
import canonicalisation
import database as db
import pickle
from pathlib import Path




CSV_RAW_REACTIONS_FILE_NAME = "raw_test.csv"
PICKELED_REACTION_DATABASE_FILE_NAME = "reactions_test.db"
PTH_MODEL_NAME = "model.pth"

penalty_importance = 1
BUCKET_SIZE = 100
BATCH_SIZE = 64

folder = Path(__file__).parent

checkpoint = folder / "checkpoint"

files = [file.name for file in checkpoint.iterdir() if file.is_file()]

best_name = ""

files_nums = []

best_nums = (-1, -1, -1)


for name in files:
  #three numbers epoch, batch_key, batch_element

  parts = name.removesuffix(".pth").split("_")

  file_epoch = int(parts[2])
  file_bacth_key = int(parts[5])
  file_batch_element = int(parts[8])

  nums = (file_epoch, file_bacth_key, file_batch_element)

  if nums > best_nums:
    best_nums = nums
    best_name = name

PTH_MODEL_NAME = best_name


reactions_file = Path(__file__).parent / PICKELED_REACTION_DATABASE_FILE_NAME
model_file = Path(__file__).parent / "checkpoint" / PTH_MODEL_NAME

if reactions_file.is_file():

  with open(reactions_file, "rb") as file:

    database = pickle.load(file)

else:

  database = db.Database(CSV_RAW_REACTIONS_FILE_NAME, BUCKET_SIZE, BATCH_SIZE, db.ignore)
  database.load_data()
  database.canonicalise_mapped()
  database.tokenise()

  with open(PICKELED_REACTION_DATABASE_FILE_NAME, "wb") as file:

    pickle.dump(database ,file)



vocab_size = t.SmilesReader.vocab_size()
ignoring_index = vocab_size+2

model = md.Seq2Seq(vocab_size+3, 256, 3, 256, vocab_size, vocab_size+1, vocab_size+2)

if model_file.is_file():
  try:
    state_dict = torch.load(model_file, map_location="cpu", weights_only=False)
    uncom_model_state = {
      key.removeprefix("_orig_mod."): value
      for key, value in state_dict["model_state_dict"].items()
    }
    model.load_state_dict(uncom_model_state)

  except:
    raise ValueError(f"The state dict in file {PTH_MODEL_NAME} is corrupted")

else:
  raise ValueError(f"This file does not exist: {PTH_MODEL_NAME}")

criteron = nn.CrossEntropyLoss(ignore_index=ignoring_index)

examine_loss = 0
validity_rate = 0 
top_1 = 0

for u in range(len(database.reactions)):
  src = database.reactions[u].reactants_tokens.unsqueeze(0)
  trg = torch.cat([torch.tensor([vocab_size]),database.reactions[u].products_tokens, torch.tensor([vocab_size+1])]).unsqueeze(0)

  logits = model.forward(src)
  
  d = logits.shape[1] - trg[:, 1:].shape[1]

  factor = d > 0
 
  if factor:
    pad = torch.full((1, logits.shape[1] - trg[:, 1:].shape[1]), vocab_size + 2, dtype=trg.dtype, device=trg.device)
    padded = torch.cat([trg[:, 1:], pad], dim=1)
    new_target = padded
  else:
    cut = trg[:, 1:logits.shape[1] + 1]
    new_target = cut

  loss = criteron(logits.transpose(1,2), new_target)

  loss = loss + (abs(d)+d)/(2*vocab_size)

  smiles = t.SmilesReader.detokenise(logits.argmax(dim=-1).tolist()[0], vocab_size, vocab_size+1, vocab_size+2)

  valid = True
  separate_logits = smiles.split(".")
  for part in separate_logits:
    if not validation.validate_smiles(part):
      valid = False
  if not valid:
    validity_rate += 0
    print("invalid")
  else:
    validity_rate += 1
    print("valid")
    if canonicalisation.canonicalise_mapped(smiles) == database.reactions[u].products_canonical:
      top_1 += 1

  

  examine_loss += loss.item()


print("Top 1: " + str(top_1/len(database.reactions)))
print("Loss with penalty (only for larger than target): " + str(examine_loss/len(database.reactions)))
print("validity_rate: " + str(validity_rate/len(database.reactions)))
