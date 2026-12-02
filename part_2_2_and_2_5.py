import random
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create plus/minus operand signs
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality matches the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)      # Randomized y coordinates

    for i in range(number_of_images): # Generate line coordinates
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '*':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '/':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)

    return blank_images

def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    Returns a string of len()=max_len, containing the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)

def create_data(highest_integer, num_addends=2, operands=['+', '-']):
    """
    Creates the following data for all pairs of integers up to [1:highest integer][+/-][1:highest_integer]:

    @return:
    X_text: '51+21' -> text query of an arithmetic operation (5)
    X_img : Stack of MNIST images corresponding to the query (5 x 28 x 28) -> sequence of 5 images of size 28x28
    y_text: '72 ' -> answer of the arithmetic text query
    y_img : Stack of MNIST images corresponding to the answer (3 x 28 x 28) -> sequence of 3 images of size 28x28
    """
    num_indices = [np.where(MNIST_labels == i)[0] for i in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text = []
    X_img = []
    y_text = []
    y_img = []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # Create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.

# Illustrate the generated query/answer pairs
unique_characters = '0123456789+- '       # All unique characters used in the queries (13 in total: digits 0-9, operands +, -, and space ' ')
highest_integer = 99                      # Highest value of integers contained in the queries

max_int_length = len(str(highest_integer))# Maximum number of characters in an integer
max_query_length = max_int_length * 2 + 1 # Maximum length of the query string (e.g. '22+10')
max_answer_length = 3                     # Maximum length of the answer string (e.g. '-98')

# Load MNIST dataset via torchvision
mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
MNIST_data = mnist_train.data.numpy()
MNIST_labels = mnist_train.targets.numpy()

# Create the data
X_text, X_img, y_text, y_img = create_data(highest_integer)
print("Data shapes:")
print(f"X_text: {X_text.shape}, X_img: {X_img.shape}, y_text: {y_text.shape}, y_img: {y_img.shape}")

## Display sample query/answer pairs
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1, 2, i + 1)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(3):
    display_sample(np.random.randint(0, len(X_text)))

# One-hot encoding/decoding the text queries/answers so that they can be processed using RNNs
def encode_labels(labels, max_len=3):
    n = len(labels)
    length = len(labels[0])
    char_map = dict(zip(unique_characters, range(len(unique_characters))))
    one_hot = np.zeros([n, length, len(unique_characters)], dtype=np.float32)
    for i, label in enumerate(labels):
        for j, char in enumerate(label):
            one_hot[i, j, char_map[char]] = 1.0
    return torch.tensor(one_hot, dtype=torch.float32)

def decode_labels(logits_or_onehot):
    if isinstance(logits_or_onehot, torch.Tensor):
        pred = torch.argmax(logits_or_onehot, dim=2).cpu().numpy()
    else:
        pred = np.argmax(logits_or_onehot, axis=2)
    predicted = [''.join([unique_characters[i] for i in seq]) for seq in pred]
    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

print(f"X_text_onehot shape: {X_text_onehot.shape}, y_text_onehot shape: {y_text_onehot.shape}")

class Text2TextRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len
        
        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, batch_first=True)
        
        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        
        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x) # h_n: (1, Batch, hidden_size)
        
        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)
        
        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                # (Batch, 3, vocab_size)
        return logits

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_text_onehot, y_text_onehot, test_size=0.2, random_state=42
)

# Convert one-hot target tensors to integer class indices for CrossEntropyLoss: (N, 3)
y_train_indices = torch.argmax(y_train, dim=2)
y_test_indices = torch.argmax(y_test, dim=2)

train_dataset = TensorDataset(X_train, y_train_indices)
test_dataset = TensorDataset(X_test, y_test_indices)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Instantiate model, optimizer, and loss criterion
model = Text2TextRNN(vocab_size=len(unique_characters), hidden_size=256).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# Training loop
epochs = 10
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        logits = model(batch_x) # (Batch, 3, 13)
        # Flatten batch and sequence dimensions for cross entropy
        loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_x)

    # Evaluate sequence accuracy on test set
    model.eval()
    correct_sequences = 0
    total_sequences = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=2) # (Batch, 3)
            correct_sequences += (preds == batch_y).all(dim=1).sum().item()
            total_sequences += len(batch_x)

    seq_acc = correct_sequences / total_sequences
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/len(train_dataset):.4f} - Test Seq Accuracy: {seq_acc*100:.2f}%")

# Inspect predictions on sample queries
model.eval()
with torch.no_grad():
    sample_inputs = X_test[:10].to(device)
    sample_logits = model(sample_inputs)
    decoded_inputs = decode_labels(sample_inputs)
    decoded_preds = decode_labels(sample_logits)
    decoded_trues = decode_labels(y_test[:10])

    print("\nSample Predictions:")
    for query, pred, true in zip(decoded_inputs, decoded_preds, decoded_trues):
        status = "✓" if pred == true else "✗"
        print(f"Query: '{query}' | Predicted: '{pred}' | True: '{true}' [{status}]")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Character-level and sequence-level accuracy
def accuracy_metrics(preds, targets):
    matches = preds == targets
    return matches.float().mean().item(), matches.all(dim=1).float().mean().item()


@torch.no_grad()
def predict_logits(model, X, batch_size=1024):
    model.eval()
    return torch.cat([
        model(X[i:i + batch_size].to(device)).cpu()
        for i in range(0, len(X), batch_size)
    ])


def run_experiment(test_size, seed=0, epochs=10, num_layers=1):
    set_seed(seed)

    X_train, X_test, y_train, y_test, Xs_train, Xs_test, ys_train, ys_test = train_test_split(
        X_text_onehot, y_text_onehot, X_text, y_text,
        test_size=test_size, random_state=seed
    )

    y_train_idx = torch.argmax(y_train, dim=2)
    y_test_idx = torch.argmax(y_test, dim=2)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train_idx),
        batch_size=128, shuffle=True
    )

    if num_layers == 1:
        model = Text2TextRNN(vocab_size=len(unique_characters), hidden_size=256).to(device)
    else:
        model = Text2TextRNN_MultiLayer(vocab_size=len(unique_characters), hidden_size=256,
                                        num_layers=num_layers).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_x)

        train_preds = torch.argmax(predict_logits(model, X_train), dim=2)
        test_preds = torch.argmax(predict_logits(model, X_test), dim=2)

        train_char, train_seq = accuracy_metrics(train_preds, y_train_idx)
        test_char, test_seq = accuracy_metrics(test_preds, y_test_idx)

        history.append({
            'epoch': epoch + 1,
            'loss': total_loss / len(X_train),
            'train_char': train_char,
            'train_seq': train_seq,
            'test_char': test_char,
            'test_seq': test_seq
        })

    return model, pd.DataFrame(history), (X_test, y_test, Xs_test, ys_test)


splits = {'50/50': 0.5, '25/75': 0.75, '10/90': 0.9}
seeds = [0, 1, 2]
EPOCHS = 100

results, histories, keep = [], {}, {}

for name, test_size in splits.items():
    for seed in seeds:
        model, hist, test_data = run_experiment(test_size, seed=seed, epochs=EPOCHS)
        last = hist.iloc[-1]

        results.append({
            'split': name, 'seed': seed,
            'train_char': last.train_char, 'train_seq': last.train_seq,
            'test_char': last.test_char, 'test_seq': last.test_seq
        })

        histories[(name, seed)] = hist

        if seed == seeds[0]:
            keep[name] = (model, test_data)

        print(
            f"{name} seed={seed}: train seq {last.train_seq*100:.1f}% | "
            f"test char {last.test_char*100:.1f}% | test seq {last.test_seq*100:.1f}%"
        )

res = pd.DataFrame(results)

summary = (
    res.groupby('split', sort=False)[['train_char', 'test_char', 'train_seq', 'test_seq']]
    .mean() * 100
).round(1)

summary['gap_seq'] = (summary.train_seq - summary.test_seq).round(1)

print("Mean accuracy (%) over seeds:")
print(summary)
res.to_csv('task2_2_results.csv', index=False)


names = list(splits)
x = np.arange(len(names))
width = 0.2

fig, ax = plt.subplots(figsize=(7, 4))

accuracy_types = [
    ('train_char', 'Train char'), ('test_char', 'Test char'),
    ('train_seq', 'Train seq'), ('test_seq', 'Test seq')
]

for i, (column, label) in enumerate(accuracy_types):
    means = [res[res.split == name][column].mean() * 100 for name in names]
    ax.bar(x + (i - 1.5) * width, means, width, label=label)

ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(0, 105)
ax.legend(ncol=2)
ax.set_title(f'Accuracy by split (avg over {len(seeds)} seeds, {EPOCHS} epochs)')

plt.tight_layout()
plt.savefig('task2_2_accuracy_by_split.png', dpi=200)
plt.show()

def describe(query):
    query = query.strip()
    op = '+' if '+' in query else '-'
    a, b = (int(s) for s in query.split(op))
    answer = a + b if op == '+' else a - b
    carry = (a % 10 + b % 10 >= 10) if op == '+' else (a % 10 < b % 10)

    return {
        'a': a, 'b': b, 'op': op,
        'negative': answer < 0,
        'carry': carry,
        'operand_digits': f"{len(str(a))}d{op}{len(str(b))}d",
        'answer_len': len(str(answer))
    }


def build_error_table(name):
    model, (X_test, y_test, Xs_test, ys_test) = keep[name]
    logits = predict_logits(model, X_test)
    preds = decode_labels(logits)

    pred_idx = torch.argmax(logits, dim=2)
    true_idx = torch.argmax(y_test, dim=2)

    rows = []

    for query, pred, target, pi, ti in zip(Xs_test, preds, ys_test, pred_idx, true_idx):
        wrong_pos = (pi != ti).tolist()

        rows.append({
            'query': query, 'pred': pred, 'true': target,
            'correct': pred == target,
            **describe(query),
            'err_pos0': wrong_pos[0],
            'err_pos1': wrong_pos[1],
            'err_pos2': wrong_pos[2]
        })

    return pd.DataFrame(rows)


errs = {name: build_error_table(name) for name in names}


fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
width = 0.25

# Error rate per output character position
for i, name in enumerate(names):
    error_rates = [errs[name][f'err_pos{p}'].mean() * 100 for p in range(3)]
    axes[0].bar(np.arange(3) + (i - 1) * width, error_rates, width, label=name)

axes[0].set_xticks(range(3))
axes[0].set_xticklabels(['char 1', 'char 2', 'char 3'])
axes[0].set_title('Error rate per output position')
axes[0].set_ylabel('Error rate (%)')
axes[0].legend(title='train/test')

# Sequence error rate by operation and carry/borrow
for ax, column, title in [
    (axes[1], 'op', 'by operation'),
    (axes[2], 'carry', 'by carry / borrow')
]:
    table = pd.DataFrame({
        name: (1 - errs[name].groupby(column)['correct'].mean()) * 100
        for name in names
    })

    table.plot.bar(ax=ax, rot=0, legend=False)
    ax.set_title(f'Sequence error rate {title}')
    ax.set_xlabel('')

plt.tight_layout()
plt.savefig('task2_2_failure_modes.png', dpi=200)
plt.show()


for name in names:
    df = errs[name]
    wrong = df[~df.correct]

    print(f"\n---------- Split {name}: {len(wrong)}/{len(df)} wrong ({len(wrong)/len(df)*100:.1f}%) ----------")
    print("Errors per output position (% of all test samples):", {
        f'pos{k}': round(df[f'err_pos{k}'].mean() * 100, 1)
        for k in range(3)
    })

    print(wrong.sample(min(5, len(wrong)), random_state=0)[['query', 'pred', 'true']].to_string(index=False))

class Text2TextRNN_MultiLayer(nn.Module):
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256,
                 max_target_len=max_answer_length, num_layers=2):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len

        # Encoder: stacked LSTM
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size,
                               num_layers=num_layers, batch_first=True)

        # Decoder and output layer
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        _, (h_n, _) = self.encoder(x)                 # h_n: (num_layers, Batch, hidden_size)
        context = h_n[-1].unsqueeze(1)                # top layer only: (Batch, 1, hidden_size)
        decoder_input = context.repeat(1, self.max_target_len, 1)
        decoder_out, _ = self.decoder(decoder_input)
        return self.fc(decoder_out)


results_2layers = []

for name, test_size in splits.items():
    for seed in seeds:
        model, hist, test_data = run_experiment(test_size, seed=seed, epochs=EPOCHS, num_layers=2)
        last = hist.iloc[-1]

        results_2layers.append({
            'split': name, 'seed': seed,
            'train_char': last.train_char, 'train_seq': last.train_seq,
            'test_char': last.test_char, 'test_seq': last.test_seq
        })

        print(
            f"(2 layers) {name} seed {seed}: train seq {last.train_seq*100:.1f}% | "
            f"test char {last.test_char*100:.1f}% | test seq {last.test_seq*100:.1f}%"
        )

res_2l = pd.DataFrame(results_2layers)
res_2l.to_csv('task2_5_results.csv', index=False)

columns = ['train_char', 'test_char', 'train_seq', 'test_seq']

def mean_table(df):
    table = (df.groupby('split', sort=False)[columns].mean() * 100).round(1)
    table['gap_seq'] = (table.train_seq - table.test_seq).round(1)
    return table

summary_1l = mean_table(res)
summary_2l = mean_table(res_2l)

print("1 layer, mean accuracy (%):")
print(summary_1l)
print("\n2 layers, mean accuracy (%):")
print(summary_2l)

# Test accuracy, 1 layer vs 2 layers
x = np.arange(len(names))
width = 0.2

fig, ax = plt.subplots(figsize=(7, 4))

bars = [
    ('Test char, 1 layer', summary_1l.test_char), ('Test char, 2 layers', summary_2l.test_char),
    ('Test seq, 1 layer', summary_1l.test_seq), ('Test seq, 2 layers', summary_2l.test_seq)
]

for i, (label, values) in enumerate(bars):
    ax.bar(x + (i - 1.5) * width, values.loc[names].values, width, label=label)

ax.set_xticks(x)
ax.set_xticklabels(names)
ax.set_ylabel('Test accuracy (%)')
ax.set_ylim(0, 105)
ax.legend(ncol=2, fontsize=8)
ax.set_title(f'1 vs 2 encoder layers (avg over {len(seeds)} seeds, {EPOCHS} epochs)')

plt.tight_layout()
plt.savefig('task2_5_layers_comparison.png', dpi=200)
plt.show()