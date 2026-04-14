import os
import pickle
import numpy as np
import threading

import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
import face_recognition


# Serialize access to dlib/face_recognition calls and embedding pickle files.
FACE_MODEL_LOCK = threading.Lock()
PICKLE_IO_LOCK = threading.Lock()


def setup_theme(root: tk.Tk):
    style = ttk.Style(root)
    try:
        style.theme_use('clam')
    except Exception:
        pass

    style.configure('TFrame', background='#0f172a')
    style.configure('Header.TLabel', background='#0f172a', foreground='#e2e8f0',
                    font=('Segoe UI Semibold', 18))
    style.configure('Title.TLabel', background='#0f172a', foreground='#e2e8f0',
                    font=('Segoe UI Semibold', 22))
    style.configure('Body.TLabel', background='#0f172a', foreground='#cbd5e1',
                    font=('Segoe UI', 11))
    style.configure('TButton', font=('Segoe UI Semibold', 12))
    style.map('TButton',
              foreground=[('active', '#0f172a')],
              background=[('active', '#e2e8f0')])


def get_button(window, text, color, command, fg='white'):
    btn = ttk.Button(window, text=text.title(), command=command)
    return btn


def get_img_label(window):
    label = ttk.Label(window)
    label.grid(row=0, column=0)
    return label


def get_text_label(window, text):
    label = ttk.Label(window, text=text, style='Body.TLabel')
    return label


def get_entry_text(window):
    inputtxt = tk.Text(window,
                       height=2,
                       width=15, font=("Segoe UI", 16))
    return inputtxt


def msg_box(title, description):
    messagebox.showinfo(title, description)


def normalize_face_image(img):
    """
    Prepare an image for dlib/face_recognition.

    dlib expects a 3-channel uint8 numpy array stored contiguously in memory.
    Cropped numpy views often keep the original frame stride, which can trigger
    ``compute_face_descriptor(): incompatible function arguments``.
    """
    if img is None:
        return None

    arr = np.asarray(img)
    if arr.size == 0:
        return None

    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.shape[2] != 3:
            raise ValueError(
                f"Unsupported image shape for face recognition: {arr.shape}"
            )
    else:
        raise ValueError(
            f"Unsupported image shape for face recognition: {arr.shape}"
        )

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            min_val = float(np.min(arr))
            max_val = float(np.max(arr))
            if 0.0 <= min_val and max_val <= 1.0:
                arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


def safe_face_encodings(img, known_face_locations=None, num_jitters=1):
    """
    Wrapper around face_recognition.face_encodings() that normalizes the input
    image first, especially for numpy slices/crops coming from OpenCV frames.
    """
    try:
        safe_img = normalize_face_image(img)
    except ValueError as e:
        print(f"Warning: {e}")
        return []

    if safe_img is None:
        return []

    with FACE_MODEL_LOCK:
        return face_recognition.face_encodings(
            safe_img,
            known_face_locations=known_face_locations,
            num_jitters=num_jitters,
        )


def recognize(img, db_path, tolerance=0.6):
    """
    Improved recognition function that uses multiple face angles for better accuracy
    """
    embeddings_unknown = safe_face_encodings(img)
    if len(embeddings_unknown) == 0:
        return 'no_persons_found'
    else:
        embeddings_unknown = embeddings_unknown[0]

    db_dir = sorted(os.listdir(db_path))
    
    best_match_name = 'unknown_person'
    best_match_distance = float('inf')
    
    with PICKLE_IO_LOCK:
        for filename in db_dir:
            if not filename.endswith('.pickle'):
                continue

            path_ = os.path.join(db_path, filename)

            try:
                with open(path_, 'rb') as file:
                    stored_data = pickle.load(file)

                # Handle both old format (single embedding) and new format (list of embeddings)
                if isinstance(stored_data, list):
                    embeddings_list = stored_data
                else:
                    embeddings_list = [stored_data]

                if not embeddings_list:
                    continue

                distances = face_recognition.face_distance(embeddings_list, embeddings_unknown)
                min_distance = np.min(distances)

                if min_distance < best_match_distance:
                    best_match_distance = min_distance
                    best_match_name = filename[:-7]  # Remove .pickle extension

            except Exception as e:
                print(f"Error loading {filename}: {e}")
                continue
    
    # Check if the best match is within tolerance
    if best_match_distance <= tolerance:
        return best_match_name
    else:
        return 'unknown_person'


def save_multiple_embeddings(embeddings_list, name, db_path):
    """
    Save multiple face embeddings for a person to improve recognition accuracy
    """
    file_path = os.path.join(db_path, f'{name}.pickle')
    tmp_path = file_path + '.tmp'

    # Keep only valid 128-d vectors to avoid corrupt/invalid data in db.
    cleaned_new = []
    for emb in embeddings_list or []:
        arr = np.asarray(emb, dtype=np.float32)
        if arr.ndim == 1 and arr.shape[0] == 128:
            cleaned_new.append(arr)

    if not cleaned_new:
        raise ValueError('No valid embeddings to save.')

    with PICKLE_IO_LOCK:
        if os.path.exists(file_path):
            try:
                with open(file_path, 'rb') as file:
                    existing_embeddings = pickle.load(file)

                if isinstance(existing_embeddings, list):
                    all_embeddings = existing_embeddings + cleaned_new
                else:
                    all_embeddings = [existing_embeddings] + cleaned_new
            except Exception:
                all_embeddings = cleaned_new
        else:
            all_embeddings = cleaned_new

        # Atomic replace to avoid readers seeing partial pickle contents.
        with open(tmp_path, 'wb') as file:
            pickle.dump(all_embeddings, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, file_path)

    return len(all_embeddings)

