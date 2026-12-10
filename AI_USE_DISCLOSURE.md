# AI-Use Disclosure

| Item | Details |
|---|---|
| **Tool / version** | Claude Opus 5.5 (Anthropic), used through Claude Code for the midterm and the final |

## Midterm

| Item | Details |
|---|---|
| **Purpose** | Creating templates (the README structure and this disclosure sheet), reorganizing my existing analysis code into a standalone notebook (`analysis.ipynb`, now `speed_analysis.ipynb`) and helper module (`f1_analysis.py`), and building the race visualization in my Streamlit app |
| **Streamlit app work** | Fixed an HTML rendering bug in my original app. Built the race view as a separate HTML/JavaScript file (`race.html`) that `app.py` loads, so the animation runs smoothly in the browser. The race view includes: a Monza track map drawn from FastF1 position data; top-down cars in approximate 2025 team liveries with tire-compound wheel rings; play/pause, playback speed and a lap scrubber; live speed, gear, throttle and DRS readouts; DRS zones detected from FastF1's DRS telemetry channel; numbered corners from FastF1's circuit info; and a winner banner at the end of the lap. It also has a speed chart with dots that follow the cars, hover tooltips, zoom and pan, and click-to-jump, which replaced my original Altair speed chart. Claude also switched team names and colors to come from FastF1's session results, added a lighter shade and dashed line to tell teammates apart, and restructured `app.py` around these changes |
| **How output was checked** | I reviewed each template and filled in or edited the project-specific content myself. I re-ran the reorganized notebook and confirmed its outputs match my original analysis. I also ran the app locally on the 2025 Italian GP qualifying data, tried several driver pairs, and checked that lap and sector times, team colors, DRS zones, corners and the winner match the FastF1 data. |
| **My own contribution** | The project question, data selection and cleaning decisions, the original analysis code, the original Streamlit app (data loading, driver selection, driver cards, lap and sector time comparison, and the first version of the race animation and speed chart), the analysis visualizations, interpretation, and conclusions. I directed the race view changes (which features to add, the visual style, and the requirements for team colors, DRS zones, corners and the chart) and reviewed the results |

## Final project

| Item | Details |
|---|---|
| **Data pipeline** | Claude wrote `race_data.py` to download and clean the OpenF1 race data, following the races, cleaning rules and checks I specified |
| **Tire model** | Claude wrote `degradation.py` to implement the models and validation I asked for: a compound-average baseline, linear, polynomial and RBF models, splits by whole stint, a 20-seed noise check, and leave-one-race-out |
| **Corner analysis and notebooks** | I wrote `corner_speed.py`, `speed_analysis.ipynb` and `tire_degradation.ipynb` with Claude's help |
| **Streamlit app** | Claude wrote the new tabs (Home, Duels, Data & preparation, Analysis & modeling, Limitations) from my direction. I reviewed a mockup of each feature before it was built and asked for changes |
| **README** | I researched the related projects, and Claude compiled them into the README's Related Work section |
| **How output was checked** | I reviewed a mockup of each feature before it was built, then reviewed the finished feature in the app and asked for fixes. I ran both notebooks myself and compared their numbers with the app. The repository has automated tests for the data, the model and the app |
| **My own contribution** | I chose to extend the midterm from one qualifying lap to race strategy, and I set the three questions: speed, tires, and duels. I picked the six races to cover a range of tire wear, and I approved swapping wet Silverstone for Spielberg. I specified what the pipeline should pull and how laps should be cleaned. I specified the tire model: separate tire age from fuel, compare a baseline with linear, polynomial and RBF models, and split by whole stints as in HW08. I wrote `corner_speed.py` and both notebooks with Claude's help. I came up with the idea of showing tire wear in the car simulation and by corner. That led to the stint replay, the fresh vs worn corner comparison, and the Duels tab. I set the rule that every new feature gets a mockup first. I chose between design options, such as the ghost car and fresh vs worn views for the stint replay, and asked for changes before anything was built. I asked for the pit garage and the Home tab, and decided against a full live race replay. I researched the related projects for the README. I reviewed every feature and wrote the interpretation and conclusions |

The analysis, findings, and interpretations are my own.
