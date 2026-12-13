import cv2
import mediapipe as mp
import numpy as np
import time
import pygame
import math
import os
from settings import parse_args


# ============================================================
# GENERAL SETTINGS
# ============================================================

WINDOW_NAME = "COMPUTER VISION // INSTRUCTOR INTRO"

OPTIONS = parse_args()
CAMERA_INDEX = OPTIONS.camera
CAMERA_ROTATE_180 = OPTIONS.rotate
CAMERA_MIRROR = not OPTIONS.no_mirror

# ملفات الصوت موجودة هنا
AUDIO_FOLDER = OPTIONS.audio_dir

MUATH_SOUND = os.path.join(AUDIO_FOLDER, "guest_one.mp3")
BARAA_SOUND = os.path.join(AUDIO_FOLDER, "guest_two.mp3")
AHMAD_SOUND = os.path.join(AUDIO_FOLDER, "ahmad_intro.mp3")

# مدة شاشة كل محاضر.
# الصوت يبدأ بعد 1.55 ثانية، لذلك هذه القيم تشمل مدة الصوت + وقت ظهور الشاشة.
INTRO_DURATION_BY_PERSON = {
    "MUATH": 8.0,   # صوت معاذ ≈ 6 ثواني
    "BARAA": 10.0,  # صوت براءه ≈ 8 ثواني
    "AHMAD": 13.0   # صوت أحمد ≈ 11 ثانية
}


# ============================================================
# MUATH SETTINGS
# ============================================================

MUATH_MIN_POINTS = 35
MUATH_MIN_CIRCLE_SIZE = 130
MUATH_CLOSE_DISTANCE = 85
MUATH_DRAW_TIMEOUT = 4.0


# ============================================================
# BARAA SETTINGS
# ============================================================

BARAA_ALIGN_SECONDS = 2.5
BARAA_START_DISTANCE_RATIO = 0.26
BARAA_RIFT_COMPLETE_RATIO = 0.55


# ============================================================
# AHMAD SETTINGS
# ============================================================

AHMAD_CHARGE_SECONDS = 5.5

AHMAD_START_DISTANCE_RATIO = 0.24
AHMAD_TEAR_START_RATIO = 0.28
AHMAD_OPEN_DISTANCE_RATIO = 0.48

AHMAD_HAND_LOSS_GRACE = 1.2
AHMAD_RELEASE_TIMEOUT = 8.0


# ============================================================
# MEDIAPIPE
# ============================================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.65
)


# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(CAMERA_INDEX)
if not camera.isOpened():
    camera.release()
    hands.close()
    raise SystemExit("Could not open webcam. Try --camera 1 or check camera permissions.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


# ============================================================
# FULL SCREEN
# ============================================================

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

if OPTIONS.fullscreen:
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )


# ============================================================
# MAIN SEQUENCE
# ============================================================

# MOATH -> BARAA -> AHMAD -> DONE

current_stage = {"circle": "MUATH", "rift": "BARAA", "energy": "AHMAD"}[OPTIONS.stage]
pending_stage = None


# ============================================================
# INTRO VARIABLES
# ============================================================

intro_active = False
intro_person = None
intro_start = 0
voice_started = False


# ============================================================
# MUATH VARIABLES
# ============================================================

muath_drawing = False
muath_draw_start = 0
muath_path = []
muath_locked = False
muath_lock_start = 0
muath_circle_center = None
muath_circle_radius = 0


# ============================================================
# BARAA VARIABLES
# ============================================================

baraa_stage = 0
baraa_align_start = 0


# ============================================================
# AHMAD VARIABLES
# ============================================================

ahmad_stage = 0
ahmad_charge_start = 0
ahmad_full_charge_time = 0
ahmad_last_seen_time = 0
ahmad_last_p1 = None
ahmad_last_p2 = None
ahmad_max_tear_progress = 0


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def clamp(value, minimum=0.0, maximum=1.0):
    return max(
        minimum,
        min(maximum, value)
    )


def distance(p1, p2):
    return math.hypot(
        p2[0] - p1[0],
        p2[1] - p1[1]
    )


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def centered_text(
    frame,
    text,
    y,
    scale,
    color,
    thickness=2
):

    size = cv2.getTextSize(
        text,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        thickness
    )[0]

    x = (
        frame.shape[1]
        - size[0]
    ) // 2

    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def cinematic_bars(frame):

    h, w, _ = frame.shape

    bar = int(h * 0.07)

    cv2.rectangle(
        frame,
        (0, 0),
        (w, bar),
        (0, 0, 0),
        -1
    )

    cv2.rectangle(
        frame,
        (0, h - bar),
        (w, h),
        (0, 0, 0),
        -1
    )


# ============================================================
# HAND FUNCTIONS
# ============================================================

def get_hand_center(
    hand,
    width,
    height
):

    xs = []
    ys = []

    for lm in hand.landmark:

        xs.append(
            int(lm.x * width)
        )

        ys.append(
            int(lm.y * height)
        )

    return (
        int(sum(xs) / len(xs)),
        int(sum(ys) / len(ys))
    )


def get_index_tip(
    hand,
    width,
    height
):

    tip = hand.landmark[8]

    return (
        int(tip.x * width),
        int(tip.y * height)
    )


def is_pointing(hand):

    lm = hand.landmark

    index_up = (
        lm[8].y < lm[6].y
    )

    middle_down = (
        lm[12].y > lm[10].y
    )

    ring_down = (
        lm[16].y > lm[14].y
    )

    pinky_down = (
        lm[20].y > lm[18].y
    )

    return (
        index_up
        and middle_down
        and ring_down
        and pinky_down
    )


def is_open_palm(hand):

    lm = hand.landmark

    index_up = (
        lm[8].y < lm[6].y
    )

    middle_up = (
        lm[12].y < lm[10].y
    )

    ring_up = (
        lm[16].y < lm[14].y
    )

    pinky_up = (
        lm[20].y < lm[18].y
    )

    return (
        index_up
        and middle_up
        and ring_up
        and pinky_up
    )


# ============================================================
# RESET MUATH
# ============================================================

def reset_muath():

    global muath_drawing
    global muath_draw_start
    global muath_path
    global muath_locked
    global muath_lock_start
    global muath_circle_center
    global muath_circle_radius

    muath_drawing = False
    muath_draw_start = 0
    muath_path = []
    muath_locked = False
    muath_lock_start = 0
    muath_circle_center = None
    muath_circle_radius = 0


# ============================================================
# RESET BARAA
# ============================================================

def reset_baraa():

    global baraa_stage
    global baraa_align_start

    baraa_stage = 0
    baraa_align_start = 0


# ============================================================
# RESET AHMAD
# ============================================================

def reset_ahmad():

    global ahmad_stage
    global ahmad_charge_start
    global ahmad_full_charge_time
    global ahmad_last_seen_time
    global ahmad_last_p1
    global ahmad_last_p2
    global ahmad_max_tear_progress

    ahmad_stage = 0
    ahmad_charge_start = 0
    ahmad_full_charge_time = 0
    ahmad_last_seen_time = 0
    ahmad_last_p1 = None
    ahmad_last_p2 = None
    ahmad_max_tear_progress = 0


def reset_all_gestures():

    reset_muath()
    reset_baraa()
    reset_ahmad()


# ============================================================
# AUDIO
# ============================================================

AUDIO_READY = False

try:

    if not OPTIONS.mute:
        pygame.mixer.init()
        AUDIO_READY = True

except pygame.error as error:

    print(
        "Audio initialization error:",
        error
    )


def play_sound(filename):

    if not AUDIO_READY:
        return

    if not os.path.exists(filename):

        print(
            "Audio file not found:",
            filename
        )

        return

    try:

        pygame.mixer.music.stop()

        pygame.mixer.music.load(
            filename
        )

        pygame.mixer.music.play()

    except pygame.error as error:

        print(
            "Audio playback error:",
            error
        )


# ============================================================
# START INTRO
# ============================================================

def start_intro(
    person,
    next_stage
):

    global intro_active
    global intro_person
    global intro_start
    global voice_started
    global pending_stage

    intro_active = True
    intro_person = person
    intro_start = time.time()

    voice_started = False
    pending_stage = next_stage

    reset_all_gestures()


# ============================================================
# PERSON INTRO
# ============================================================

def draw_person_intro(
    frame,
    person,
    elapsed
):

    h, w, _ = frame.shape

    if person == "MUATH":

        first_name = "GUEST"
        last_name = "ONE"

        signature = (
            "CIRCLE SIGNATURE // 01"
        )

    elif person == "BARAA":

        first_name = "GUEST"
        last_name = "TWO"

        signature = (
            "VERTICAL RIFT // 02"
        )

    else:

        first_name = "AHMAD ATEF"
        last_name = "ALOMARI"

        signature = (
            "ENERGY CORE // FINAL"
        )


    # FLASH

    if elapsed < 0.16:

        frame[:] = (
            255,
            255,
            255
        )

        return


    frame[:] = (
        3,
        3,
        6
    )


    if elapsed < 0.45:
        return


    # SIGNATURE VERIFIED

    if elapsed < 1.30:

        centered_text(
            frame,
            "SIGNATURE VERIFIED",
            int(h * 0.48),
            0.90,
            (220, 220, 220),
            2
        )


        if person == "MUATH":

            radius = int(
                40
                + (elapsed - 0.45) * 100
            )

            cv2.circle(
                frame,
                (
                    w // 2,
                    int(h * 0.63)
                ),
                max(10, radius),
                (180, 180, 180),
                2,
                cv2.LINE_AA
            )


        elif person == "BARAA":

            length = int(
                (elapsed - 0.45)
                / 0.85
                * h * 0.35
            )

            cv2.line(
                frame,
                (
                    w // 2,
                    h // 2 - length
                ),
                (
                    w // 2,
                    h // 2 + length
                ),
                (220, 220, 220),
                3,
                cv2.LINE_AA
            )


        else:

            radius = int(
                20
                + (elapsed - 0.45) * 65
            )

            cv2.circle(
                frame,
                (
                    w // 2,
                    int(h * 0.64)
                ),
                max(10, radius),
                (230, 230, 230),
                3,
                cv2.LINE_AA
            )

        return


    if elapsed < 1.65:
        return


    cv2.putText(
        frame,
        signature,
        (
            int(w * 0.055),
            int(h * 0.14)
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (110, 110, 120),
        1,
        cv2.LINE_AA
    )


    reveal = clamp(
        (elapsed - 1.65)
        / 0.9
    )

    scale = 2.1
    thickness = 5


    size1 = cv2.getTextSize(
        first_name,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        thickness
    )[0]


    size2 = cv2.getTextSize(
        last_name,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        thickness
    )[0]


    x1 = (
        w - size1[0]
    ) // 2

    x2 = (
        w - size2[0]
    ) // 2

    y1 = int(
        h * 0.46
    )

    y2 = int(
        h * 0.61
    )


    text_layer = np.zeros_like(
        frame
    )


    cv2.putText(
        text_layer,
        first_name,
        (x1, y1),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (248, 248, 248),
        thickness,
        cv2.LINE_AA
    )


    cv2.putText(
        text_layer,
        last_name,
        (x2, y2),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (248, 248, 248),
        thickness,
        cv2.LINE_AA
    )


    reveal_width = int(
        w * reveal
    )


    frame[
        :,
        0:reveal_width
    ] = cv2.max(
        frame[
            :,
            0:reveal_width
        ],
        text_layer[
            :,
            0:reveal_width
        ]
    )


    line_width = int(
        w
        * 0.55
        * ease_out(reveal)
    )


    cv2.line(
        frame,
        (
            w // 2
            - line_width // 2,
            int(h * 0.68)
        ),
        (
            w // 2
            + line_width // 2,
            int(h * 0.68)
        ),
        (205, 205, 210),
        2
    )


    if reveal > 0.65:

        centered_text(
            frame,
            "COMPUTER VISION INSTRUCTOR",
            int(h * 0.76),
            0.78,
            (160, 160, 170),
            2
        )


    if elapsed > 4.0:

        if person == "AHMAD":

            final_message = (
                "THE TEAM IS COMPLETE"
            )

        else:

            final_message = (
                "INSTRUCTOR VERIFIED"
            )

        centered_text(
            frame,
            final_message,
            int(h * 0.87),
            0.60,
            (220, 220, 225),
            1
        )


# ============================================================
# MUATH PATH
# ============================================================

def draw_muath_path(
    frame,
    points
):

    if len(points) < 2:
        return

    for i in range(
        1,
        len(points)
    ):

        cv2.line(
            frame,
            points[i - 1],
            points[i],
            (160, 70, 20),
            9,
            cv2.LINE_AA
        )

    for i in range(
        1,
        len(points)
    ):

        cv2.line(
            frame,
            points[i - 1],
            points[i],
            (255, 230, 170),
            3,
            cv2.LINE_AA
        )


# ============================================================
# MUATH CIRCLE CHECK
# ============================================================

def check_muath_circle(
    points
):

    if len(points) < MUATH_MIN_POINTS:

        return (
            False,
            None,
            0
        )


    xs = [
        p[0]
        for p in points
    ]

    ys = [
        p[1]
        for p in points
    ]


    shape_width = (
        max(xs)
        - min(xs)
    )

    shape_height = (
        max(ys)
        - min(ys)
    )


    if (
        shape_width
        < MUATH_MIN_CIRCLE_SIZE
        or
        shape_height
        < MUATH_MIN_CIRCLE_SIZE
    ):

        return (
            False,
            None,
            0
        )


    if (
        distance(
            points[0],
            points[-1]
        )
        >
        MUATH_CLOSE_DISTANCE
    ):

        return (
            False,
            None,
            0
        )


    cx = int(
        sum(xs)
        / len(xs)
    )

    cy = int(
        sum(ys)
        / len(ys)
    )


    center = (
        cx,
        cy
    )


    radii = []

    for point in points:

        radii.append(
            distance(
                center,
                point
            )
        )


    mean_radius = (
        sum(radii)
        / len(radii)
    )


    variance = (
        sum(
            (
                r
                - mean_radius
            ) ** 2
            for r in radii
        )
        / len(radii)
    )


    std = math.sqrt(
        variance
    )


    if (
        std
        >
        mean_radius * 0.45
    ):

        return (
            False,
            None,
            0
        )


    ratio = (
        shape_width
        /
        max(
            shape_height,
            1
        )
    )


    if (
        ratio < 0.55
        or
        ratio > 1.80
    ):

        return (
            False,
            None,
            0
        )


    return (
        True,
        center,
        int(mean_radius)
    )


# ============================================================
# MUATH LOCK
# ============================================================

def draw_muath_lock(
    frame,
    center,
    radius,
    elapsed
):

    pulse = int(
        7
        * math.sin(
            time.time() * 10
        )
    )


    cv2.circle(
        frame,
        center,
        radius + 20 + pulse,
        (120, 80, 40),
        6,
        cv2.LINE_AA
    )


    cv2.circle(
        frame,
        center,
        radius + 5,
        (255, 225, 170),
        3,
        cv2.LINE_AA
    )


    centered_text(
        frame,
        "CIRCLE SIGNATURE LOCKED",
        60,
        0.75,
        (240, 240, 240),
        2
    )


# ============================================================
# BARAA ALIGNMENT
# ============================================================

def draw_baraa_alignment(
    frame,
    p1,
    p2,
    progress
):

    h, w, _ = frame.shape

    midpoint = (
        (
            p1[0]
            + p2[0]
        ) // 2,
        (
            p1[1]
            + p2[1]
        ) // 2
    )


    cv2.line(
        frame,
        p1,
        p2,
        (220, 210, 240),
        2,
        cv2.LINE_AA
    )


    radius = int(
        20
        + progress * 45
    )


    cv2.circle(
        frame,
        midpoint,
        radius,
        (205, 185, 230),
        3,
        cv2.LINE_AA
    )


    cv2.circle(
        frame,
        midpoint,
        6,
        (255, 255, 255),
        -1
    )


    centered_text(
        frame,
        "DUAL PALM ALIGNMENT",
        int(h * 0.13),
        0.72,
        (230, 230, 235),
        2
    )


    centered_text(
        frame,
        f"SYNCHRONIZATION {int(progress * 100):02d}%",
        int(h * 0.20),
        0.65,
        (190, 190, 200),
        2
    )


# ============================================================
# BARAA VERTICAL RIFT
# ============================================================

def draw_vertical_rift(
    clean_frame,
    progress
):

    h, w, _ = clean_frame.shape

    result = np.zeros_like(
        clean_frame
    )

    progress = clamp(
        progress
    )

    center_y = (
        h // 2
    )

    max_gap = int(
        h * 0.49
    )

    gap = int(
        max_gap * progress
    )


    top_height = (
        center_y - gap
    )


    if top_height > 0:

        result[
            0:top_height,
            :
        ] = clean_frame[
            gap:center_y,
            :
        ]


    bottom_start = (
        center_y + gap
    )

    bottom_height = (
        h - bottom_start
    )


    if bottom_height > 0:

        result[
            bottom_start:h,
            :
        ] = clean_frame[
            center_y:
            center_y + bottom_height,
            :
        ]


    if progress > 0.01:

        top_edge = (
            center_y - gap
        )

        bottom_edge = (
            center_y + gap
        )


        cv2.line(
            result,
            (0, top_edge),
            (w, top_edge),
            (255, 255, 255),
            3,
            cv2.LINE_AA
        )


        cv2.line(
            result,
            (0, bottom_edge),
            (w, bottom_edge),
            (255, 255, 255),
            3,
            cv2.LINE_AA
        )


    centered_text(
        result,
        f"VERTICAL RIFT {int(progress * 100):02d}%",
        int(h * 0.50),
        0.65,
        (190, 190, 200),
        2
    )


    return result


# ============================================================
# AHMAD ENERGY
# ============================================================

def draw_ahmad_energy(
    frame,
    center,
    left_hand,
    right_hand,
    progress,
    current_time
):

    h, w, _ = frame.shape

    cx, cy = center


    radius = int(
        16
        + progress * 62
    )


    glow = np.zeros_like(
        frame
    )


    cv2.circle(
        glow,
        center,
        radius + 75,
        (100, 45, 5),
        -1
    )


    cv2.circle(
        glow,
        center,
        radius + 45,
        (200, 100, 15),
        -1
    )


    cv2.circle(
        glow,
        center,
        radius + 20,
        (255, 190, 50),
        -1
    )


    glow = cv2.GaussianBlur(
        glow,
        (0, 0),
        35
    )


    frame[:] = cv2.addWeighted(
        frame,
        1.0,
        glow,
        0.8 * progress,
        0
    )


    particle_count = int(
        25
        + progress * 75
    )


    for i in range(
        particle_count
    ):

        phase = (
            current_time * 0.42
            + i * 0.053
        ) % 1.0


        particle_distance = (
            330
            * (1 - phase)
            + radius
        )


        angle = (
            i * 2.399
            + current_time
            * (
                0.45
                if i % 2 == 0
                else -0.38
            )
        )


        px = int(
            cx
            + math.cos(angle)
            * particle_distance
        )


        py = int(
            cy
            + math.sin(angle)
            * particle_distance
        )


        cv2.circle(
            frame,
            (px, py),
            max(
                1,
                int(phase * 4)
            ),
            (255, 220, 140),
            -1,
            cv2.LINE_AA
        )


    cv2.line(
        frame,
        left_hand,
        center,
        (255, 180, 60),
        2,
        cv2.LINE_AA
    )


    cv2.line(
        frame,
        right_hand,
        center,
        (255, 180, 60),
        2,
        cv2.LINE_AA
    )


    rotation = int(
        current_time * 100
    )


    for ring in range(3):

        ring_radius = (
            radius
            + 25
            + ring * 20
        )


        cv2.ellipse(
            frame,
            center,
            (
                ring_radius,
                int(ring_radius * 0.42)
            ),
            rotation + ring * 110,
            15,
            310,
            (255, 190, 80),
            2,
            cv2.LINE_AA
        )


    pulse = int(
        6
        * math.sin(
            current_time * 12
        )
    )


    core_radius = max(
        6,
        radius - 12 + pulse
    )


    cv2.circle(
        frame,
        center,
        core_radius,
        (255, 225, 160),
        -1,
        cv2.LINE_AA
    )


    cv2.circle(
        frame,
        center,
        max(
            3,
            int(core_radius * 0.42)
        ),
        (255, 255, 255),
        -1
    )


    centered_text(
        frame,
        "ENERGY CORE SYNCHRONIZATION",
        int(h * 0.13),
        0.75,
        (240, 240, 240),
        2
    )


    centered_text(
        frame,
        f"CHARGE {int(progress * 100):02d}%",
        int(h * 0.20),
        0.70,
        (220, 220, 220),
        2
    )


# ============================================================
# AHMAD HORIZONTAL TEAR
# ============================================================

def draw_horizontal_tear(
    clean_frame,
    progress
):

    h, w, _ = clean_frame.shape

    output = np.zeros_like(
        clean_frame
    )

    progress = clamp(
        progress
    )


    center_x = (
        w // 2
    )


    gap = int(
        w
        * 0.48
        * progress
    )


    left_width = (
        center_x - gap
    )


    if left_width > 0:

        output[
            :,
            0:left_width
        ] = clean_frame[
            :,
            gap:center_x
        ]


    right_start = (
        center_x + gap
    )


    right_width = (
        w - right_start
    )


    if right_width > 0:

        output[
            :,
            right_start:w
        ] = clean_frame[
            :,
            center_x:
            center_x + right_width
        ]


    if progress > 0.01:

        cv2.line(
            output,
            (
                center_x - gap,
                0
            ),
            (
                center_x - gap,
                h
            ),
            (255, 255, 255),
            3,
            cv2.LINE_AA
        )


        cv2.line(
            output,
            (
                center_x + gap,
                0
            ),
            (
                center_x + gap,
                h
            ),
            (255, 255, 255),
            3,
            cv2.LINE_AA
        )


    centered_text(
        output,
        f"LINK FRACTURE {int(progress * 100):02d}%",
        h - 55,
        0.65,
        (190, 190, 190),
        2
    )


    return output


# ============================================================
# DONE SCREEN
# ============================================================

def draw_done_screen(
    frame
):

    h, w, _ = frame.shape

    frame[:] = (
        3,
        3,
        6
    )


    centered_text(
        frame,
        "ALL INSTRUCTORS VERIFIED",
        int(h * 0.37),
        1.0,
        (230, 230, 230),
        2
    )


    cv2.line(
        frame,
        (
            int(w * 0.25),
            int(h * 0.45)
        ),
        (
            int(w * 0.75),
            int(h * 0.45)
        ),
        (180, 180, 180),
        2
    )


    centered_text(
        frame,
        "GUEST ONE",
        int(h * 0.55),
        0.65,
        (150, 150, 160),
        1
    )


    centered_text(
        frame,
        "GUEST TWO",
        int(h * 0.62),
        0.65,
        (150, 150, 160),
        1
    )


    centered_text(
        frame,
        "AHMAD ATEF ALOMARI",
        int(h * 0.69),
        0.65,
        (230, 230, 235),
        2
    )


    centered_text(
        frame,
        "COMPUTER VISION SESSION INITIALIZED",
        int(h * 0.83),
        0.72,
        (220, 220, 225),
        2
    )


# ============================================================
# MAIN LOOP
# ============================================================

try:
    while True:

        ret, frame = camera.read()


        if not ret:
            break


        # CAMERA ORIENTATION

        if CAMERA_ROTATE_180:

            frame = cv2.rotate(
                frame,
                cv2.ROTATE_180
            )


        if CAMERA_MIRROR:

            frame = cv2.flip(
                frame,
                1
            )


        clean_frame = frame.copy()

        current_time = time.time()

        height, width, _ = frame.shape


        # ========================================================
        # INTRO
        # ========================================================

        if intro_active:

            elapsed = (
                current_time
                - intro_start
            )


            intro = np.zeros_like(
                frame
            )


            draw_person_intro(
                intro,
                intro_person,
                elapsed
            )


            # يبدأ الصوت مرة واحدة فقط
            if (
                elapsed >= 1.55
                and
                not voice_started
            ):

                if intro_person == "MUATH":

                    play_sound(
                        MUATH_SOUND
                    )


                elif intro_person == "BARAA":

                    play_sound(
                        BARAA_SOUND
                    )


                elif intro_person == "AHMAD":

                    play_sound(
                        AHMAD_SOUND
                    )


                voice_started = True


            cv2.imshow(
                WINDOW_NAME,
                intro
            )


            # مدة مختلفة لكل شخص، مع عدم الانتقال إذا كان الصوت ما زال يعمل.
            intro_duration = INTRO_DURATION_BY_PERSON.get(
                intro_person,
                8.0
            )

            audio_still_playing = (
                AUDIO_READY
                and
                pygame.mixer.music.get_busy()
            )

            if (
                elapsed >= intro_duration
                and
                not audio_still_playing
            ):

                intro_active = False
                current_stage = pending_stage
                pending_stage = None

                reset_all_gestures()


            if (
                cv2.waitKey(1)
                & 0xFF
                == ord("q")
            ):

                break


            continue


        # ========================================================
        # DONE
        # ========================================================

        if current_stage == "DONE":

            done_frame = np.zeros_like(
                frame
            )

            draw_done_screen(
                done_frame
            )

            cv2.imshow(
                WINDOW_NAME,
                done_frame
            )


            if (
                cv2.waitKey(1)
                & 0xFF
                == ord("q")
            ):

                break


            continue


        # ========================================================
        # HAND DETECTION
        # ========================================================

        rgb = cv2.cvtColor(
            clean_frame,
            cv2.COLOR_BGR2RGB
        )


        result = hands.process(
            rgb
        )


        detected_hands = []


        if result.multi_hand_landmarks:

            for hand in result.multi_hand_landmarks:

                detected_hands.append(
                    {
                        "hand": hand,

                        "center":
                            get_hand_center(
                                hand,
                                width,
                                height
                            ),

                        "open":
                            is_open_palm(
                                hand
                            ),

                        "pointing":
                            is_pointing(
                                hand
                            )
                    }
                )


        # ========================================================
        # MOATH
        # ========================================================

        if current_stage == "MUATH":

            centered_text(
                frame,
                "INSTRUCTOR 01 // GUEST ONE",
                50,
                0.67,
                (195, 195, 195),
                1
            )


            centered_text(
                frame,
                "DRAW THE CIRCLE SIGNATURE",
                height - 50,
                0.68,
                (180, 180, 180),
                1
            )


            if muath_locked:

                draw_muath_lock(
                    frame,
                    muath_circle_center,
                    muath_circle_radius,
                    current_time
                    - muath_lock_start
                )


                if (
                    current_time
                    - muath_lock_start
                    >= 0.8
                ):

                    start_intro(
                        "MUATH",
                        "BARAA"
                    )


            else:

                pointing_hand = None


                for item in detected_hands:

                    if item["pointing"]:

                        pointing_hand = item
                        break


                if pointing_hand is not None:

                    tip = get_index_tip(
                        pointing_hand["hand"],
                        width,
                        height
                    )


                    cv2.circle(
                        frame,
                        tip,
                        9,
                        (255, 255, 255),
                        -1,
                        cv2.LINE_AA
                    )


                    if not muath_drawing:

                        muath_drawing = True
                        muath_draw_start = current_time
                        muath_path = [tip]


                    elif (
                        len(muath_path) == 0
                        or
                        distance(
                            muath_path[-1],
                            tip
                        ) > 5
                    ):

                        muath_path.append(
                            tip
                        )


                    draw_muath_path(
                        frame,
                        muath_path
                    )


                    detected, center, radius = (
                        check_muath_circle(
                            muath_path
                        )
                    )


                    if detected:

                        muath_locked = True
                        muath_circle_center = center
                        muath_circle_radius = radius
                        muath_lock_start = current_time


                    elif (
                        current_time
                        - muath_draw_start
                        >
                        MUATH_DRAW_TIMEOUT
                    ):

                        reset_muath()


                elif muath_drawing:

                    draw_muath_path(
                        frame,
                        muath_path
                    )


                    if (
                        current_time
                        - muath_draw_start
                        >
                        MUATH_DRAW_TIMEOUT
                    ):

                        reset_muath()


        # ========================================================
        # BARAA
        # ========================================================

        elif current_stage == "BARAA":

            centered_text(
                frame,
                "INSTRUCTOR 02 // GUEST TWO",
                50,
                0.67,
                (195, 195, 200),
                1
            )


            centered_text(
                frame,
                "ALIGN BOTH PALMS",
                height - 50,
                0.70,
                (185, 185, 195),
                1
            )


            if len(detected_hands) == 2:

                h1 = detected_hands[0]
                h2 = detected_hands[1]

                p1 = h1["center"]
                p2 = h2["center"]


                hand_distance = distance(
                    p1,
                    p2
                )


                both_open = (
                    h1["open"]
                    and
                    h2["open"]
                )


                start_distance = (
                    width
                    * BARAA_START_DISTANCE_RATIO
                )


                if baraa_stage == 0:

                    if (
                        both_open
                        and
                        hand_distance
                        < start_distance
                    ):

                        baraa_stage = 1
                        baraa_align_start = current_time


                elif baraa_stage == 1:

                    if (
                        not both_open
                        or
                        hand_distance
                        >= start_distance
                    ):

                        reset_baraa()


                    else:

                        progress = clamp(
                            (
                                current_time
                                - baraa_align_start
                            )
                            /
                            BARAA_ALIGN_SECONDS
                        )


                        draw_baraa_alignment(
                            frame,
                            p1,
                            p2,
                            progress
                        )


                        if progress >= 1.0:

                            baraa_stage = 2


                elif baraa_stage == 2:

                    vertical_distance = abs(
                        p1[1]
                        - p2[1]
                    )


                    required_distance = (
                        height
                        * BARAA_RIFT_COMPLETE_RATIO
                    )


                    rift_progress = clamp(
                        vertical_distance
                        /
                        required_distance
                    )


                    frame = draw_vertical_rift(
                        clean_frame,
                        rift_progress
                    )


                    if rift_progress >= 1.0:

                        start_intro(
                            "BARAA",
                            "AHMAD"
                        )


            elif baraa_stage != 0:

                reset_baraa()


        # ========================================================
        # AHMAD
        # ========================================================

        elif current_stage == "AHMAD":

            centered_text(
                frame,
                "FINAL INSTRUCTOR // AHMAD ATEF ALOMARI",
                50,
                0.67,
                (210, 210, 210),
                1
            )


            hands_visible = (
                len(detected_hands) == 2
            )


            current_distance = None
            p1 = None
            p2 = None
            midpoint = None


            if hands_visible:

                p1 = detected_hands[0][
                    "center"
                ]

                p2 = detected_hands[1][
                    "center"
                ]


                current_distance = distance(
                    p1,
                    p2
                )


                midpoint = (
                    (
                        p1[0]
                        + p2[0]
                    ) // 2,
                    (
                        p1[1]
                        + p2[1]
                    ) // 2
                )


                ahmad_last_p1 = p1
                ahmad_last_p2 = p2
                ahmad_last_seen_time = current_time


            start_distance = (
                width
                * AHMAD_START_DISTANCE_RATIO
            )


            tear_start_distance = (
                width
                * AHMAD_TEAR_START_RATIO
            )


            open_distance = (
                width
                * AHMAD_OPEN_DISTANCE_RATIO
            )


            # WAITING

            if ahmad_stage == 0:

                centered_text(
                    frame,
                    "BRING BOTH HANDS TO THE CORE",
                    height - 50,
                    0.67,
                    (190, 190, 190),
                    1
                )


                if (
                    hands_visible
                    and
                    current_distance
                    < start_distance
                ):

                    ahmad_stage = 1
                    ahmad_charge_start = current_time
                    ahmad_last_seen_time = current_time


            # CHARGING

            elif ahmad_stage == 1:

                if not hands_visible:

                    if (
                        current_time
                        - ahmad_last_seen_time
                        >
                        AHMAD_HAND_LOSS_GRACE
                    ):

                        reset_ahmad()


                elif (
                    current_distance
                    >= start_distance
                ):

                    reset_ahmad()


                else:

                    progress = clamp(
                        (
                            current_time
                            - ahmad_charge_start
                        )
                        /
                        AHMAD_CHARGE_SECONDS
                    )


                    draw_ahmad_energy(
                        frame,
                        midpoint,
                        p1,
                        p2,
                        progress,
                        current_time
                    )


                    if progress >= 1.0:

                        ahmad_stage = 2
                        ahmad_full_charge_time = current_time
                        ahmad_last_seen_time = current_time
                        ahmad_max_tear_progress = 0


            # ENERGY LOCKED

            elif ahmad_stage == 2:

                if hands_visible:

                    draw_ahmad_energy(
                        frame,
                        midpoint,
                        p1,
                        p2,
                        1.0,
                        current_time
                    )


                    centered_text(
                        frame,
                        "ENERGY CORE LOCKED",
                        int(height * 0.14),
                        0.75,
                        (255, 255, 255),
                        2
                    )


                    centered_text(
                        frame,
                        "RELEASE",
                        height - 55,
                        1.0,
                        (255, 255, 255),
                        3
                    )


                    if (
                        current_distance
                        >
                        tear_start_distance
                    ):

                        ahmad_stage = 3


                else:

                    centered_text(
                        frame,
                        "ENERGY CORE LOCKED",
                        int(height * 0.14),
                        0.75,
                        (255, 255, 255),
                        2
                    )


                    centered_text(
                        frame,
                        "TRACKING HANDS...",
                        height - 55,
                        0.72,
                        (190, 190, 190),
                        2
                    )


                    if (
                        current_time
                        - ahmad_last_seen_time
                        >
                        AHMAD_RELEASE_TIMEOUT
                    ):

                        reset_ahmad()


            # LIVE TEAR

            elif ahmad_stage == 3:

                if hands_visible:

                    tear_progress = (
                        current_distance
                        - tear_start_distance
                    ) / (
                        open_distance
                        - tear_start_distance
                    )


                    tear_progress = clamp(
                        tear_progress
                    )


                    ahmad_max_tear_progress = max(
                        ahmad_max_tear_progress,
                        tear_progress
                    )


                else:

                    lost_time = (
                        current_time
                        - ahmad_last_seen_time
                    )


                    if (
                        lost_time
                        >
                        AHMAD_RELEASE_TIMEOUT
                    ):

                        reset_ahmad()


                frame = draw_horizontal_tear(
                    clean_frame,
                    ahmad_max_tear_progress
                )


                centered_text(
                    frame,
                    "ENERGY RELEASE",
                    55,
                    0.75,
                    (220, 220, 220),
                    2
                )


                if (
                    ahmad_max_tear_progress
                    >= 1.0
                ):

                    start_intro(
                        "AHMAD",
                        "DONE"
                    )


        # ========================================================
        # DRAW HAND LANDMARKS
        # ========================================================

        if current_stage != "DONE":

            skip_landmarks = (
                current_stage == "BARAA"
                and
                baraa_stage == 2
            ) or (
                current_stage == "AHMAD"
                and
                ahmad_stage == 3
            )


            if not skip_landmarks:

                for item in detected_hands:

                    mp_draw.draw_landmarks(
                        frame,
                        item["hand"],
                        mp_hands.HAND_CONNECTIONS,

                        mp_draw.DrawingSpec(
                            color=(220, 220, 220),
                            thickness=1,
                            circle_radius=2
                        ),

                        mp_draw.DrawingSpec(
                            color=(80, 80, 80),
                            thickness=1
                        )
                    )


        cinematic_bars(
            frame
        )


        cv2.imshow(
            WINDOW_NAME,
            frame
        )


        if (
            cv2.waitKey(1)
            & 0xFF
            == ord("q")
        ):

            break
finally:
    camera.release()

    hands.close()

    if AUDIO_READY:

        pygame.mixer.music.stop()
        pygame.mixer.quit()

    cv2.destroyAllWindows()
