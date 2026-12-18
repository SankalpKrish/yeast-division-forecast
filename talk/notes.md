# Forecasting yeast division
A 15-minute warning from microscope video
Imagine you’re watching dozens of cells through a microscope. You want to see the few minutes leading up to a division. By the time you see a new cell separate, you’ve already missed the part you wanted to watch.
This is budding yeast. The larger cell is called the mother. A small outgrowth, called a bud, grows into a daughter cell. The mother can go through this process many times.
We asked a question about the image on screen. **Using only what we’ve seen so far, can we warn someone that this cell will divide in the next 15 minutes?** We’ll come back to this exact cell and try it live.
## Questions you may get
**Why yeast?** The bud gives us a visible sign of progress. Repeated divisions also let us test several forecasts on the same mother.
**What would a warning be useful for?** It could tell a researcher which cell to watch more closely. We measured warning performance on recordings. We haven’t tested whether it saves time in a working lab.
**Where does a foundation model come in?** We started with VideoMAE, a model trained on many videos before this project. We tested what it could tell us about yeast. The final Swain model uses a different video network trained for this task.
**Did we record the footage?** We used existing microscope recordings and labels from two public datasets, DetecDiv and the Swain Lab archive.
# The 15-minute window
One prediction every 2½ minutes|A division in the next six frames
Read these pictures from left to right. Each picture in a video is a frame. The first two show the recent history. At the third picture, frame 50, we stop and ask for a forecast. The last picture is hidden from the model. We use it to check the answer.
The Swain microscope took a picture every two and a half minutes. So a 15-minute forecast covers **the next six pictures**, frames 51 through 56. The recorded division is at frame 54. That’s four steps after frame 50, giving us ten minutes of warning if we alert now.
We repeat that same question every time a new picture arrives. That’s why one division can have several chances for a warning.
## Questions you may get
**How do we know when division happened?** The dataset marks stages by hand. We use the change from a large bud to a small bud or no bud as the start of a new generation. The label gives us a consistent frame to score against. The exact physical separation may happen between images.
**Why 15 minutes?** We wanted to ask whether division was close enough for a researcher to start watching. A five-minute window would give us just one future picture in DetecDiv. A much longer window would let a warning count even if division was still a long way off. Fifteen minutes gives us three future pictures in DetecDiv and six in Swain. That lets us ask the same question in both labs despite the different camera speeds.
**How long is that for a yeast cell?** For context, we looked at consecutive recorded divisions of the same mother in the Swain test data. Across 392 gaps, the middle value was 70 minutes. So 15 minutes is roughly the last fifth of a typical gap in these recordings. Individual cells varied. This is a check on the timescale, not how we originally chose 15 minutes.
**Is there something special about minute 15?** We didn’t identify a biological switch at that point or establish that 15 minutes was optimal. To find the most useful window, we’d need to compare alternatives on the same cells and ask how much preparation time researchers need.
**Why exclude the current frame?** If the recorded division is already visible, a warning cannot help someone prepare for it.
**What does a negative example mean?** The next six frames contain no recorded division. The cell may still divide later.
# Testing on unseen views
50 cells in the DetecDiv test set|86 cells across three Swain views|Separate cells for setting cutoffs
The two labs gave us a way to ask two different questions. With DetecDiv, we asked whether a model could learn something useful from video. With Swain, we asked how well a forecast would work on a microscope view it had never seen.
A view is one patch of the microscope’s field. Pictures of the same patch taken seconds or minutes apart can be almost identical. If we mixed those pictures randomly, a model could look good simply because it recognized the scene.
So we kept **entire views out of training**. In Swain, we took turns testing on each of three views. The four pictures here show different mother cells from one view.
## Questions you may get
**What are training, reference and test cells?** Training cells teach the model what to look for. Separate reference cells help decide how to combine its scores and how high a score should trigger an alert. Test cells tell us how well those choices worked on unseen footage.
**How did the Swain split work?** For each test view, the other two supplied training and reference cells. Roughly a quarter of the cells in each of those views were reserved as references. We repeated this until each view had served as the test once.
**Why 50 and 86 cells?** DetecDiv’s published test position supplied 50 cells and 600 sampled clips. Across the three Swain test views, 86 cells supplied 14,704 eligible forecasts and 478 distinct divisions. These are separate experiments.
**How can 86 cells give 478 divisions?** A mother can produce several daughters over its lifetime. A single division can also appear in several overlapping 15-minute windows.
# Frame order in VideoMAE
Same eight frames per clip|Highest average precision after shuffling|Uncertain advantage over ordered video
Imagine I give you eight photos of one cell. Would you do better if I told you the order? That’s what we tested with VideoMAE. It turns a short video into a set of numbers describing what it sees. We trained a small model to use those numbers to score each clip.
Let’s number the pictures from 1 to 8, with 1 being the oldest and 8 the most recent. Each bar shows a different test.
**Repeated frame.** We show picture 8 eight times. It looks like a paused video. This tells us how much the model can predict just from how the cell looks right now.
**Ordered video.** We play pictures 1 through 8 in the order the microscope took them. Now the model can see how the bud grew over 35 minutes. Comparing this with the paused video tells us whether seeing the cell’s history helps.
**Shuffled video.** We mix up those same eight pictures. The model still sees the bud at different sizes, but it loses the correct sequence of changes. Comparing this with ordered video helps us ask whether the order itself matters.
**Adapted video.** We play the pictures in order again. This time, the model has had extra practice with yeast videos. We hid parts of the training images and asked it to fill in what was missing. We wanted to see whether learning to recognize details in yeast footage would also help it predict division.
For each clip, the model gives a score. A higher score means it expects the cell to divide in the next 15 minutes. Imagine you only have time to check a few clips. You’d start with the ones the model scored highest. **Average precision** tells us how well that strategy works. The more often clips followed by a division come first, the higher the bar.
The shuffled pictures scored 0.360, compared with 0.326 for pictures in time order. Would shuffling still come out ahead if we had tested a different group of cells? When we repeated the comparison with different groups drawn from our 50 test cells, **the winner sometimes changed**. So we can’t confidently say that mixing up the pictures helps. Next, we tried the model on footage from another lab.
## Questions you may get
**Why repeat the last image?** VideoMAE expects video input. Repetition keeps the input length the same while removing any information about change over time.
**Why eight pictures?** That was our chosen clip length. DetecDiv records every five minutes. Eight pictures have seven gaps, spanning 35 minutes.
**What stayed frozen?** The pretrained video model kept its original weights. For each input type, we trained a logistic regression classifier, a simple model that turns the video description into a score.
**What is adapted video?** We also let the model practice filling in hidden parts of yeast footage. It improved at reconstruction, but forecast AP was 0.323 versus 0.326 for ordinary ordered video.
**How is average precision calculated?** Imagine we have three video clips, each with a different score. We put the clip with the highest score first, the next highest second and the lowest last. Then we check what actually happened in the 15 minutes after each clip. Let’s say the first and third cells divided, and the second didn’t.
Each time we reach a clip followed by a division, we pause and ask, “Of the clips we’ve checked so far, how many were followed by a division?”
At the first clip, it’s one out of one, or 100%. The second cell didn’t divide, so we keep going. At the third clip, it’s two out of three, or about 67%. We average those two percentages and get **about 83%**. The second clip brought the score down because we had to check it before finding the other division.
**How sure are we that shuffling the pictures helps?** Shuffling won on the 50 cells we tested. But what if a few particular cells gave it most of that advantage?
Imagine writing each cell’s number on a slip of paper and putting all 50 slips in a bowl. We draw a number, write it down and put the slip back. After 50 draws, some cells appear twice or more and others are missing. The computer did this many times. Each time, it compared both ways of showing the pictures using exactly the same selection of cells and all their test clips.
Sometimes the pictures in time order scored higher. Sometimes the shuffled pictures did. That’s why we’re unsure which would work better on new cells.
**What do the uncertainty numbers mean?** We subtracted the time-order score from the shuffled score. The original difference was 0.034. The middle 95% of the differences from our repeated draws ranged from −0.057 to +0.125. A negative number favors time order, a positive number favors shuffling, and zero means a tie. The range covers all three possibilities.
# Only 2 of 161 divisions detected
Swain footage with the DetecDiv cutoff|A new model trained on Swain recordings
We took the model that scored highest on DetecDiv and used it on Swain footage without changing the rule for sending an alert. **It warned us about only two of 161 divisions** in that transfer test.
The chart helps explain what we checked next. In this sample, 17.5% of the prediction windows contained a division. A random ranking would give an average precision around 0.175. The model reached only 0.195.
So even when we looked beyond the original alert rule, the model struggled to put the right clips first. We decided to train on Swain footage and look more closely at how the cells changed over time.
## Questions you may get
**What is the cutoff?** It’s the minimum score that triggers an alert. A model can rank clips fairly well and still miss events if its scores rarely reach that minimum.
**Why compare 0.195 with 0.175?** A random selection tends to contain the same fraction of positive examples as the whole sample. That fraction gives a useful baseline for average precision.
**Why did transfer fail?** The cameras sampled at different intervals. We matched the elapsed time, but performance remained poor. The experiment cannot identify which recording differences caused the drop.
**Why 161 divisions here and 478 later?** This transfer check used sampled clips. The later Swain evaluation covered all eligible forecast windows in the three test views.
# Timing the next division
Five focus depths combined into three channels|35 minutes of history before the first forecast|Imminent versus later division
Here’s one mother cell over 50 minutes. We’ve spaced the pictures out to fit the slide. The model sees every available step, including the ones between these pictures.
The challenge is that a large bud may stay large for a while. One picture could tell us that the bud looks mature. We also want to know **how soon the cell is likely to divide**.
The new model builds up a record of what it has seen so far. It learns to distinguish a division due within 15 minutes from one likely to happen later. At each step, it gives us one score. We call that the sequence score.
## Questions you may get
**What are the three focal planes?** A focal plane is the depth where the microscope gives the sharpest picture. Imagine turning the focus knob a little at a time. A bud that looks blurry at one depth may become clearer at another.
**How far apart were they?** In the original DetecDiv recordings, the microscope took three pictures spaced **1.35 micrometres** apart. If we call the middle depth zero, the three relative positions were **−1.35 µm, 0 µm and +1.35 µm**. The distance from the first to the last was 2.70 µm. A micrometre is one thousandth of a millimetre.
**How were the five Swain focal planes combined into three channels?** Imagine five black-and-white photos of the same cell, each focused at a different depth. The researchers combined them into one image. Each pixel in that image holds three brightness values, one each for red, green and blue. Those three sets of values are called channels.
**How can five images fit into three channels?** DetecDiv has a tool that lets you choose how much each photo contributes to red, green and blue. For example, two photos could both contribute to red. That would give us one red value at each pixel, even though it came from two depths. This example explains how the tool works. The paper doesn’t specify which depths contributed to each channel or how much each contributed.
**What did we do in our project?** We received the images already combined. We used all three channels for the forecast and displayed the green channel on this slide. We can’t identify it as a particular focus depth. The paper also doesn’t give the spacing between the five Swain depths.
**Why wait 35 minutes?** It gives the model a history of changes before the first prediction and matches the time spanned by the DetecDiv clips. Swain needs 14 gaps of 2½ minutes to cover that period. Later predictions can use a longer history.
**How does the model learn timing?** Training labels tell it how far away the next recorded division is. It learns scores for six time ranges. The first three cover the next 15 minutes. It compares their combined evidence with the later ranges.
**How do we keep the forecast fair?** At any decision point, the model sees only images up to that point. Future labels tell us how to train and evaluate it. They are never part of the image input.
# Measuring bud growth
Separate mother and bud masks|21 measurements of size and growth
The image on the left is what the microscope recorded. On the right is the model’s estimate of which parts belong to the mother and which belong to the bud. The mother is cyan and the bud is red. We call these colored maps **masks**.
Now we can ask a concrete question. How much of the pair is bud? If the mother covers 80 units of area and the bud covers 20, the bud’s share is 20 out of 100, or 20%. That’s an example of the calculation.
We repeat those measurements over time. A second model uses 21 measurements of size and growth to give us a shape score. We now have two opinions about the same cell. How should we combine them?
## Questions you may get
**How does the model draw the masks?** A network learned from images where people had marked the cell regions. It estimates how likely each pixel is to belong to the mother or bud. Adding up those estimates gives an approximate area.
**Why measure a ratio?** A bud of a particular size can look relatively large on a small mother and small on a large mother. The ratio gives that size some context.
**Why 21 measurements?** We included several ways of describing size, short- and longer-term growth, and changes in growth rate. Twenty-one is the set we tested. We did not prove that every measurement is necessary.
**How do measurements become a forecast?** A series of small decision trees learns rules from labeled examples. Each new tree helps correct errors made by the earlier ones. This method is called boosting.
**Can the masks be wrong?** Yes. For example, a blurry edge can change the estimated area. We average areas over three frames to reduce short-lived fluctuations.
# Timing and shape together
Two scores per frame|Weights learned from reference cells
The video model can follow changes in appearance. The shape model measures how the bud grows. Sometimes they disagree. We used cells with known outcomes to learn how much influence each score should have.
The chart compares four versions. The plain sequence model and the shape model scored almost the same on their own. Teaching the sequence model about timing raised average precision to 0.463. **Combining timing and shape brought it to 0.517.**
That tells us the combination ranked clips better. But if you were sitting at the microscope, you’d probably ask a more practical question. How many extra divisions would I catch?
## Questions you may get
**What is a weight?** It is a number that controls how strongly a particular input affects the final score. Weights come from fitting examples with known outcomes.
**How exactly are the scores combined?** We convert each score to log odds, a scale that spreads out values near zero and one. We put both on comparable scales. Logistic regression learns a weighted sum plus a starting value and converts the result back to a score between zero and one. We call this fusion.
**Why not just take the average?** A simple average gives both scores equal influence. Fitting weights lets the reference examples guide their influence. This chart doesn’t test every possible way of combining them.
**What does the mean represent?** We calculated average precision for each test view and gave all three views equal weight. Combining the models improved AP in all three views.
# 24 more divisions detected
Combined model versus timing alone|10% false alarms for each model|Cutoffs matched after testing
There’s an easy way to catch every division. Keep the alarm on all day. That would also interrupt us every time nothing was about to happen.
So we gave each method the same allowance for false alarms. Out of every 100 windows with no division due, we allowed about ten alerts. Then we counted how many different divisions received at least one warning in time.
Read the bars from top to bottom. Each bar counts how many of the same 478 divisions got at least one warning during the 15 minutes before they happened. A longer bar means we caught more divisions.
**Bud stage — 215 divisions.** Imagine looking at a cell and asking whether it has no visible bud, a small bud or a large one. We taught the model to recognize those stages while learning to predict division. This gives us a starting point for comparison.
**Sequence — 317 divisions.** This model follows the cell through the video. It learns how the cell’s appearance changes from one picture to the next. That gives it clues about how the cell reached its current stage.
**Shape — 325 divisions.** This model uses measurements from the outlines of the mother and bud. For example, how much of their combined area belongs to the bud, and how quickly has that share changed? It uses 21 measurements to make its forecast.
**Sequence + timing — 339 divisions.** Here we give the video model an extra task during training. It learns roughly how far away the next division is. That helps it tell the difference between a large bud that is close to dividing and one that still has some time to go.
**Timing + shape — 363 divisions.** We take the forecast from the fourth bar and combine it with the shape forecast from the third. We learned how much weight to give each score using separate cells with known outcomes.
Compare the last two bars. Adding shape brought the count from 339 to 363. **That’s 24 extra divisions at the same false-alarm rate.**
There’s an important catch. To make that comparison, we used the answers after the test to match the rates. Let’s see what happens when we have to choose the rule in advance.
## Questions you may get
**Why 10%?** It was a common target for comparing the methods. Whether ten false alerts per hundred quiet windows is acceptable depends on the experiment.
**How did we match the rates?** For each method, we looked at its scores on test windows with no upcoming division and selected a cutoff near the top tenth of those scores. This is a retrospective comparison.
**How big is the improvement?** The difference is 24 out of 478 divisions, about five percentage points of coverage. Resampling whole cells gave a 95% interval from 1.3 to 8.7 percentage points for that difference.
**Can several alerts inflate this count?** No. For coverage, each division counts at most once.
# 358 of 478 divisions detected
Cutoffs set before testing|12½ minutes of median warning time
This time we set the alert rule using separate reference cells. Then we kept it fixed while testing each new view. We caught **358 of 478 divisions**, about three quarters. That’s what the first bar, coverage, means.
The second bar starts with the alerts instead. If you received 100 warnings, about 53 would be followed by a division within 15 minutes. That’s precision.
The last bar starts with quiet periods. Out of 100 times when no division was due, we still raised about ten alarms. That’s why 10% false alarms and 53% precision can both be true. They count different groups.
For the divisions we caught, the middle warning time was 12½ minutes. Let’s look at one of those warnings and see what the researcher would actually see.
## Questions you may get
**Why did the count fall from 363 to 358?** We changed how we picked the cutoff. Previously we used the test answers to match false-alarm rates. Here each cutoff came from other cells, so it did not have to produce exactly the same decisions.
**How did we choose the cutoff beforehand?** We sorted scores from reference windows with no division due and picked a threshold that kept false alarms near 10%. Each held-out view had its own reference cutoff.
**Why use the median warning time?** We measured from the first timely alert to each detected division and sorted the times. The median describes the middle of that list. Missed divisions have no warning time and were excluded.
**What about repeated warnings?** Precision counts every alert window. Coverage counts each division once. A run of correct alerts may therefore add several correct windows but only one detected division.
**Could we reduce interruptions?** Another rule based on unlabeled reference scores reduced false alarms to 4.4% but caught only 263 divisions. The choice depends on how costly a missed event is compared with an interruption.
# Live forecast
Held-out Swain view 02
## Walkthrough
[Select Early warning · 38. Press Play, then pause at frame 50. If you pass it, drag the slider back to 50.]
We’re back with the mother cell from the opening slide. These are recorded images. The forecast is being calculated now. With each step we give the model one more picture in time, without letting it see what happens next.
On the left is the microscope image. In the middle you can see the model’s outline of the mother and bud. On the right are the two scores we discussed. The sequence score is 0.456 and the shape score is 0.534.
**Sequence** asks how close the cell looks to dividing based on the video so far. The model follows changes in the cell’s appearance over time. Here it gives a score of 0.456 for division in the next 15 minutes.
**Shape** asks the same question using measurements. The model looks at how big the bud is compared with the mother and how fast those sizes have changed. It gives a slightly higher score of 0.534. That number describes the forecast. The separate bud share tells us how much of the cell pair is bud.
**Combined** is the score we actually use to decide whether to warn. From other cells with known outcomes, the model learned how much to rely on each clue. Here it gives 0.482, above the fixed cutoff of 0.399. All three scores run from zero to one. Higher scores mean stronger evidence for an upcoming division.
The dashed line marks the fixed cutoff. The yellow line marks when the recording shows the division.
[Point to the yellow line and the annotated division beside the slider.]
The recorded division is at frame 54. We were at frame 50. Four steps of two and a half minutes gave us ten minutes of warning.
[Select Missed event · 14. Play to frame 177 or drag the slider to 177.]
Now look at cell 14. The score is only 0.158, below the line. Yet the cell divides in the very next frame. Let’s look at all six opportunities the model had to catch that division.
## Questions you may get
**Is this live?** The microscope footage was recorded earlier. The demo runs the trained models on the selected history each time we request a forecast. It uses the recorded future only to check the answer.
**Why is 0.482 enough when it is below 0.5?** We chose the alert rule using reference cells. A score of 0.5 has no special role in that rule. For this view the chosen cutoff is about 0.399.
**Why isn’t the combined score the average of the bars?** The model learned how to combine both signals using known outcomes. It can give one more influence and adjust the overall level of the score.
**Why show these two cells?** They illustrate how an early warning and a miss look. We use all 478 divisions to judge performance.
## Demo presets
**Best settings** returns to cell 38, frame 50, original contrast, the fitted project classifier and the reference cutoff. It clears the graph. Use it to return to the published example after experimenting.
## Playback and outcome
**Annotated division** is the frame where the dataset marks a new generation. The yellow label shows the next recorded event and the time until it happens. After the last event it shows how long ago it happened. Playback pauses at each marked division. The model never receives the annotation as input.
**Cell** selects a tracked mother cell from held-out Swain view 02. The number identifies a track, not a growth stage.
**Frame slider** jumps to a decision point from 14 through 185. The model receives the available history up to that frame, even when we jump ahead. The first 14 intervals provide 35 minutes of history.
**Play and Pause** start and stop successive forecasts. Each step represents 2.5 minutes under the microscope. Playback speed depends on inference time.
## Images and measurements
**Brightfield** shows the green channel of the current image. The model uses all three channels of the combined image.
**Contrast** changes pixel intensities around mid-gray across all three channels and the entire input history. Try 0.5 to flatten contrast or 1.5 to increase it. Watch how the masks and scores respond.
**Segmentation** overlays estimated mother and bud regions in cyan and coral. Brighter color means a higher chance that the pixel belongs to that region.
**Mask opacity** changes only the overlay visibility. Slide it down to compare the colored regions with the underlying image. The model scores stay fixed.
**Bud share** estimates the bud’s fraction of the combined mother and bud area. Averaging three frames helps reduce flicker. This percentage describes relative size, not the chance of division.
## Forecast and graph
**Alert and No alert** report whether the combined score meets or exceeds the cutoff for the next 15 minutes. The comparison uses unrounded values.
**Live graph** plots combined scores vertically from 0 to 1 against frame number horizontally. The larger dot marks the current decision. Only scored frames appear, so jumps leave gaps. Changing cell, contrast or learning rate clears the trace.
## Learning-rate experiment
**Project fit** uses the original fitted fusion classifier. Select a numeric fusion learning rate to train a new classifier from zero for 25 updates on the reference cells. The image networks and shape classifier stay fixed.
**Fusion learning rate** controls how far each update moves the classifier weights. Compare 0.01, 0.3 and 10 at the same frame. Small steps can learn slowly. Large steps can overshoot. The alert cutoff stays fixed so the effect on the decision is visible.
**Loss** shows the prediction error on reference cells after updates 1 and 25. This measure, called cross-entropy, penalizes confident wrong answers most. Lower loss means the predictions fit those labels more closely. It does not establish better performance on unseen cells. Return to Best settings before reporting the project result.
# One frame too late
Cell 14, Swain view 2|No warning in frames 172–177|Annotated division and first alert at frame 178
Each dot is one forecast for cell 14. Start at frame 172. The cell will divide at frame 178, so this is our first chance to give a full 15 minutes of warning.
Follow the next five dots. They all stay below the dashed line. At frame 178, the score finally jumps to 0.470. **The alert arrives at the event itself.** Someone waiting for a warning would have missed the chance to prepare.
We can see exactly when the model was late. We can’t tell from this graph whether the problem came from the images, the masks or the timing estimate.
## Questions you may get
**Why six chances instead of seven?** Frames 172 through 177 are the six decisions before the recorded division. The seventh dot, frame 178, shows what happened when it was already too late.
**Could a lower cutoff have helped?** Yes, a cutoff of 0.20 would have caught the score of 0.211 at frame 174. We would have to test it across all cells to see how many extra false alarms it caused.
**How would we investigate the miss?** We would inspect the original frames, estimated masks and separate scores side by side over those six decisions. That could suggest a cause to test.
**Do we know it works on another microscope?** We still need a fresh test of the combined model. A separate 60× recording tested the timing model alone. It caught 66 of 211 divisions at a retrospectively matched 10% false-alarm rate.
# Thank you
Questions?
Let’s return to the question we started with. Can we warn someone before a yeast cell divides? On these recordings, we could do that for **about three out of four divisions**. For those we caught, the median warning was twelve and a half minutes.
The trade-off is that nearly half the alerts were wrong. If I were choosing a setting for a real experiment, I’d ask the person at the microscope which costs them more, an interruption or a missed division.
The next test would be to keep the model and its alert rule fixed and try them on a fresh recording. Thank you. What questions do you have?
## Questions you may get
**What did this project contribute?** We tested whether a general video model could forecast division, checked whether it travelled between labs, and compared a task-specific video model with and without explicit measurements of bud growth.
**What is the biggest limitation?** We compared multiple versions on the same three Swain views. Our preferred version may suit those recordings particularly well. A fresh test would give us a better estimate of performance elsewhere.
**Where can I find the data?** The public archives are DetecDiv, Zenodo record 6078462, and Swain Lab, Zenodo record 7018296. The project’s final report gives the evaluation details.
