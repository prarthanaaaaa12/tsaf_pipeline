import random

WORDS = {
"Pop":["shining tonight","hold on tight","dreaming in the light","feel this beat"],
"English Pop":["turn the city lights on","chasing every heartbeat","nothing feels impossible","sing beneath the stars"],
"Romantic":["my heart remembers","closer than the stars","your name in moonlight","forever in your eyes"],
"Sad":["rain across the window","what we left behind","empty streets tonight","missing every word"],
"Rap":["rise from the ground","rhythm takes the lead","break every limit","chasing a new dream"],
"Lo-fi":["slow in the evening","coffee skies are glowing","quiet thoughts unfold","time moves gently"],
"Classical":["strings in the evening","raag will paint the dawn","melody carries still","ancient rivers sing"],
"Upbeat":["run through the morning","hands up to the sky","energy is rising","nothing can hold us down"],
"Carnatic - Mohanam":["mohana ragam velgum","molam paadum maunam","veena enrum isaiyum","oliyil oru sugam"],
"Carnatic - Hamsadhwani":["hamsa nadham pongum","pallavi manam thullum","raga deepam minnum","swaram mozhi koorum"],
"Carnatic - Bhairavi":["bhairavi raagam paadum","karunai tharaiyil vanthu","nadam vazhi padai seyyum","dhyaanathil oli"],
"Carnatic - Kalyani":["kalyani raga deepam","naadham urugi vandhadhu","veena oli paravai","swara sagarame"],
"Hindi Film":["ishq ki dhun bajegi","sapno ki chadar odhe","dil ke taar hilenge","subah naye geet layegi"],
"Tamil Film":["kaadhal vaanam thookum","meen pol nenjam","thendral vanthu paadum","pirai pole nilavu"],
"Malayalam Film":["hridayam padi pokum","mazhayil neeray kathal","megha maanam thedum","pakshi pole gaanam"],
"R&B":["slow love in the midnight","body moves to the rhythm","feel the velvet melody","stay here close to me"],
"Rock":["sound of the thunder","breaking every silence","wings beyond the skyline","we light the night"],
"EDM":["drop into the starlight","pulse through every heartbeat","dance until the dawn","electric dreams alive"],
"Bollywood Dance":["nache dil ki dhun mein","rang barse saavan mein","taare chamke aaj","zara sa dil nachaye"],
"Jazz":["blue notes drifting softly","moonlight on the piano","midnight has a melody","tomorrow finds a rhyme"]
}

def line_rhyme(line):
    line=line.strip().rstrip(".,!")
    return line[0].upper()+line[1:] if line else ""

def generate_lyrics(seed_prompt, genre="Pop", mood="Happy", syllables=8, num_lines=7):
    seed=seed_prompt.strip().lower()
    pool=WORDS.get(genre,WORDS["Pop"])
    out=[]
    for i in range(max(2,min(num_lines,10))):
        if i==0 and seed:
            out.append(line_rhyme(seed))
        else:
            out.append(line_rhyme(random.choice(pool)))
    if len(out)<7:
        out += [line_rhyme(random.choice(pool)) for _ in range(7-len(out))]
    return "\n".join(out[:num_lines])
