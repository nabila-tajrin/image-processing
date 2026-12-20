# Sample images for histogram equalization

Put these three lab photos here (same files from the course/chat attachments):

| Filename | Source attachment |
|----------|-------------------|
| `bird-dark.jpeg` | bird-dark.jpeg |
| `bird-img.jpeg` | bird-img.jpeg |
| `dollar.jpg` | dollar.jpg |

### Copy from your Downloads (example)

```bash
cd ~/image-processing/03-histogram-equalization
mkdir -p data
cp ~/Downloads/bird-dark.jpeg data/
cp ~/Downloads/bird-img.jpeg data/
cp ~/Downloads/dollar.jpg data/
python histogram_equalization.py
```

Binary image upload via the automation path is limited, so the photos are kept as local `data/` files (not forced through text commits).
