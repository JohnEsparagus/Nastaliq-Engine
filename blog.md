So Now I am sorucing the data for this project
we are going to use news soruces of sentences.

I am thinking of...
80% training data roughly
and the rest 20% or so would be testing data, 

we have 70k sentences so ill do 6:1
and maybe some more for some other testing. WE will see..

From my other project i alr know normalisation will be annoying especailly for urdu.
so many similar letters

I am gonna ask AI to analyse it
AI came back with some bad news
There is Arabic words in our urdu, well this is expected.
To be honest, that can be easily fixed in my opinion.

The worst thing is that a file was corrupted so lets see if we can fix that

Doing research online it seems that we should use a CRNN or CTC, if we want fast perofrmance but a vision transformer will always natively outperform. This is a low resources language unfortunately. I hope that will change soon. 

Some background on this, there isnt much literature in pakistan in urdu, I mean there is obviously a lot lot lot of rioch amazing poetry from the likes of Philospher Poet of the east Allama iqbal but ...
People type and communicate in romanized urdu and english. Pakistanis do not type in urdu so this is just some background , although there are 250 million speakers of urdu.


ok so now we are rendering text , 64px seems good.
We must account for height, i noticed i tried to render using bbox to calcualte the boundaries but it seemed a bit too cut off.




We implemented reverse_label becausei mean from what i know a crnn just takes from left to rigght, its easier that way so if we scan the ocr and output text such that labels are reversed, what labels areare the end result so the worlds it guesses, if that is reversed, then we would have no problem because left to right and reversed labels just means its readin git back wards...

its kjust that numbers in urdu are left to right, i struggled with this reading in urdu once so....
this is a proble rigght.

as a result I just reverse the string and then reverse the digits i guess. again....


## A5: height, stride and direction

The CNN cuts the line image into vertical strips, one every STRIDE pixels. Each strip (frame) can output at most one letter, and a doubled letter like کک needs a blank between the two, so it costs 3 frames not 2. If a line has fewer frames than its label needs, CTC literally can't output it.

So I measured it on 2000 real corpus lines. Each cell is the % of lines that fit, then how tight the worst line is (frames it gets / frames it needs, 1.00 = no room at all):

```
height  stride 2       stride 4       stride 8       stride 16
48      100.0% 2.01    100.0% 1.00      0.0% 0.50      0.0% 0.24
64      100.0% 2.68    100.0% 1.33      0.1% 0.67      0.0% 0.32
80      100.0% 3.36    100.0% 1.68     52.0% 0.83      0.0% 0.41
96      100.0% 4.03    100.0% 2.01    100.0% 1.00      0.0% 0.50
```

I picked **height 64, stride 4**.
- Every line fits, and the tightest one still has a third more frames than it needs. Augmentation shrinks lines a bit and real photos won't be the same scale, so I want that slack.
- 48 / 4 fits too but at exactly 1.00, zero margin. 96 / 8 is the same story and costs more compute because the image is taller.
- Stride 8 at 64 is a cliff: basically nothing fits. That's Nastaliq. Letters in a word stack diagonally, so several letters share the same horizontal pixels. Latin text would be fine at stride 8, Urdu isn't.

**Direction: reverse_label.** The CNN reads left to right, Urdu starts on the right, so I keep the image as it looks on the page and reverse the label instead. Images stay readable when I'm debugging, which flipping would ruin.

The catch was numbers. They're written left to right inside a right-to-left line, so `سال 2020 میں` on the image reads (from the left) ں ی م, then 2 0 2 0, then ل ا س. Reversing the whole string would give 0202 and train the model to read numbers backwards. That's 6,336 lines, 9% of the corpus.

Instead of reversing digits by hand I used the Unicode bidi algorithm (python-bidi), the same thing the renderer uses to lay out the line, so the label order matches the image by construction. One extra thing turned up: the renderer mirrors brackets in RTL text (it draws `(` where you'd expect `)`) and python-bidi doesn't, so I swap them after reordering. Checked against the actual rendered glyphs.

Going back from the model's output to normal text round-trips on 67,565 of 67,573 lines. The 8 that don't are weird ones like `1-2-3`. Doesn't affect training, only how those predictions would display.

HEIGHT now lives only in sequence.py, and render.py reads it from there. With that fixed I cached a clean render of every line (572 MB, about 6 min on all cores), so training only has to pay for augmentation.


squeeze(2)                (2, 512, 100)   drop H = 1 -> (N, C, T)
permute(2, 0, 1)          (100, 2, 512)   (T, N, C) for the LSTM
lstm                      (100, 2, 512)   2 directions x hidden
fc                        (100, 2, 75)   one score per character class

(2, 1, 64, 400) -> (100, 2, 75)



Ok now its time to train....
This is the moment i have been waiting for. Finally everything is built. Lets prepare to batch stuff cause rn we cant fit any of this big images on tensors.
I learnt a lot of this from my MLVC.
I love that module.


Prediciton from train.py
Loss will be high,
'''
lines:     16, e.g. ثانیہ اور انکے والدین کا موقف جاننے کی کوشش کے باو...
alphabet:  74 characters + blank = 75 classes

one batch from pad_collate:
  images          (16, 1, 64, 1254)   (N, 1, H, widest W)
  targets         (1959,)   all 16 labels joined, ids 1..74
  input_lengths   [125, 116, 106, 213, 295, 201, 111, 312, 310, 202, 313, 58, 228, 188, 92, 160]   frames per line (width // 4)
  target_lengths  [77, 74, 69, 133, 206, 132, 77, 194, 196, 127, 207, 33, 148, 126, 61, 99]   characters per line

model:     7,693,835 weights

one forward pass:
  log_probs       (313, 16, 75)   (T, N, classes)
  every line fits: True   input_lengths <= T
  loss at step 0: 5.392
  '''

  This is the results 

      model = CRNN(num_classes())
    model.train()
    optimizer = Adam(model.parameters(), lr=1e-3)
    ctc = nn.CTCLoss(blank=0)
    for i in range(len(rows)):
        optimizer.zero_grad()
        log_probs = model(images)
        loss = ctc(log_probs, targets, input_lengths, target_lengths)
    
        loss.backward()
        optimizer.step()
        print(loss.item())

    model.eval()
    with torch.no_grad():
        preds = greedy_decode(model(images)) 
    print(preds[0], "\n", rows[0][2])

    The result of this single abtch overfit , just to check ifit works and the loss is definetely goijng down

5.439643859863281
4.696119785308838
3.867570400238037
3.3680307865142822
3.255523443222046
3.1869680881500244
3.1145732402801514
3.115304470062256
3.12113618850708
3.1021976470947266
3.0730626583099365
3.0541882514953613
3.0513949394226074
3.0531058311462402
3.050269365310669

Something is going on here, i will investigfate.
Ok the prediction si still blank which sucks but I will swithc to my gpu later for way aesier testing. 

True NVIDIA GeForce RTX 3080
(.venv) PS C:\Users\sabaah\Coding\Nastaliq-Engine> python -m src.evaluate --lines 100                                                       
Evaluating 100 clean synthetic validation lines on cuda
CER: 0.20%
WER: 1.13%

we finisbed thee training now and got this
im rlly hapopy it worked but  i tested it on r lly speceial image with a diff font and it sucked so....
I am gonna train again with other fonts in the  iakmges now.