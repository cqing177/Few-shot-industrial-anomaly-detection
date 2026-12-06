# Project modification notice: adapted for six-category VisA, disjoint calibration/reference manifests,
# or Windows file handling. See /THIRD_PARTY_NOTICES.md for the file-specific changes.
# Modified for the AIAA3201 project: explicit references, isolated calibration,
# prediction callbacks and opt-in complete-pipeline timing. See part2/README.md.
import matplotlib.pyplot as plt
import os 
import cv2
import numpy as np
from tqdm import tqdm
import faiss
import tifffile as tiff
import time
import torch

from src.utils import augment_image, dists2map, plot_ref_images, list_images
from src.post_eval import mean_top1p

def run_anomaly_detection(
        model,
        object_name,
        data_root,
        n_ref_samples,
        object_anomalies,
        plots_dir,
        save_examples = False,
        masking = None,
        mask_ref_images = False,
        rotation = False,
        knn_metric = 'L2_normalized',
        knn_neighbors = 1,
        faiss_on_cpu = False,
        seed = 0,
        save_patch_dists = True,
        save_tiffs = False,
        reference_filenames = None,
        calibration_filenames = None,
        prediction_callback = None,
        run_stats = None,
        warmup_iters = 0,
        full_pipeline_timing = False):
    """
    Main function to evaluate the anomaly detection performance of a given object/product.

    Parameters:
    - model: The backbone model for feature extraction (and, in case of DINOv2, masking).
    - object_name: The name of the object/product to evaluate.
    - data_root: The root directory of the dataset.
    - n_ref_samples: The number of reference samples to use for evaluation (k-shot). Set to -1 for full-shot setting.
    - object_anomalies: The anomaly types for each object/product.
    - plots_dir: The directory to save the example plots.
    - save_examples: Whether to save example images and plots. Default is True.
    - masking: Whether to apply DINOv2 to estimate the foreground mask (and discard background patches).
    - rotation: Whether to augment reference samples with rotation.
    - knn_metric: The metric to use for kNN search. Default is 'L2_normalized' (1 - cosine similarity)
    - knn_neighbors: The number of nearest neighbors to consider. Default is 1.
    - seed: The seed value for deterministic sampling in few-shot setting. Default is 0.
    - save_patch_dists: Whether to save the patch distances. Default is True. Required to eval detection.
    - save_tiffs: Whether to save the anomaly maps as TIFF files. Default is False. Required to eval segmentation.
    - reference_filenames: Optional ordered basenames in train/good, supplied by the course-project manifest.
    - calibration_filenames: Optional disjoint train/good basenames; scored after bank construction, never added to it.
    - prediction_callback: Optional callback receiving keyword arguments for each calibration/test prediction.
    - run_stats: Optional dict populated with bank size and CUDA memory measurements.
    - warmup_iters: Optional reference-only forward warmup before test timing.
    - full_pipeline_timing: Include scoring and official native-resolution map generation in synchronized wall time.
    """

    assert knn_metric in ["L2", "L2_normalized"]
    
    type_anomalies = list(object_anomalies[object_name]) # copy, to not modify the dataset info
    # add 'good' to the anomaly types, if exists...
    good_folder = f"{data_root}/{object_name}/test/good/"
    if os.path.exists(good_folder):
        type_anomalies.append('good')
    else:
        print(f"Warning: no 'good' test folder for {object_name} (expected to be at {good_folder})! Just running inference, no evaluation will be performed.")

    # ensure that each type is only evaluated once (in a fixed order)
    type_anomalies = sorted(set(type_anomalies))

    # Extract reference features
    features_ref = []
    images_ref = []
    masks_ref = []
    vis_background = []

    img_ref_folder = f"{data_root}/{object_name}/train/good/"
    if reference_filenames is not None:
        img_ref_samples = list(reference_filenames)
        if len(img_ref_samples) != n_ref_samples or len(set(img_ref_samples)) != len(img_ref_samples):
            raise ValueError('Explicit references must be unique and match n_ref_samples')
        for filename in img_ref_samples:
            if not filename or os.path.basename(filename) != filename or filename in ('.', '..') or not os.path.isfile(os.path.join(img_ref_folder, filename)):
                raise ValueError(f'Invalid explicit reference basename: {filename}')
    elif n_ref_samples == -1:
        # full-shot setting
        img_ref_samples = list_images(img_ref_folder)
    else:
        # few-shot setting, pick samples in deterministic fashion according to seed
        img_ref_samples = list_images(img_ref_folder)[seed*n_ref_samples:(seed + 1)*n_ref_samples]

    if len(img_ref_samples) == 0:
        raise ValueError(f"No reference samples left for {object_name} (seed {seed}, {n_ref_samples}-shot) in {img_ref_folder}!")
    if len(img_ref_samples) < n_ref_samples:
        print(f"Warning: Not enough reference samples for {object_name}! Only {len(img_ref_samples)} samples available.")

    calibration_filenames = list(calibration_filenames or [])
    if calibration_filenames and 'calibration' in type_anomalies:
        raise ValueError('The calibration callback group conflicts with a test anomaly type')
    if len(set(calibration_filenames)) != len(calibration_filenames) or set(calibration_filenames) & set(img_ref_samples):
        raise ValueError('Calibration files must be unique and disjoint from references')
    for filename in calibration_filenames:
        if not filename or os.path.basename(filename) != filename or filename in ('.', '..') or not os.path.isfile(os.path.join(img_ref_folder, filename)):
            raise ValueError(f'Invalid calibration basename: {filename}')
    
    with torch.inference_mode():
        # start measuring time (feature extraction/memory bank set up)
        if full_pipeline_timing:
            torch.cuda.synchronize()
        start_time = time.perf_counter()
        for img_ref_n in tqdm(img_ref_samples, desc="Building memory bank", leave=False):
            # load reference image...
            img_ref = f"{img_ref_folder}{img_ref_n}"
            image_ref = cv2.cvtColor(cv2.imread(img_ref, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

            # augment reference image (if applicable)...
            if rotation:
                img_augmented = augment_image(image_ref)
            else:
                img_augmented = [image_ref]
            for i in range(len(img_augmented)):
                image_ref = img_augmented[i]
                image_ref_tensor, grid_size1 = model.prepare_image(image_ref)
                features_ref_i = model.extract_features(image_ref_tensor)
                
                # compute background mask and discard background patches
                mask_ref = model.compute_background_mask(features_ref_i, grid_size1, threshold=10, masking_type=(mask_ref_images and masking))
                features_ref.append(features_ref_i[mask_ref])
                if save_examples:
                    images_ref.append(image_ref)
                    vis_image_background = model.get_embedding_visualization(features_ref_i, grid_size1, mask_ref)
                    masks_ref.append(mask_ref)
                    vis_background.append(vis_image_background)
        
        features_ref = np.concatenate(features_ref, axis=0).astype('float32')

        if faiss_on_cpu:
            # similarity search on CPU
            knn_index = faiss.IndexFlatL2(features_ref.shape[1])
        else:
            # similarity search on GPU
            res = faiss.StandardGpuResources()
            knn_index = faiss.GpuIndexFlatL2(res, features_ref.shape[1])

        if knn_metric == "L2_normalized":
            faiss.normalize_L2(features_ref)
        knn_index.add(features_ref)

        # end measuring time (for memory bank set up; in seconds, same for all test samples of this object)
        if full_pipeline_timing:
            torch.cuda.synchronize()
        time_memorybank = time.perf_counter() - start_time
        if run_stats is not None:
            run_stats.update(memory_bank_patches=int(features_ref.shape[0]), feature_dimension=int(features_ref.shape[1]),
                             memory_bank_bytes=int(features_ref.nbytes), reference_filenames=list(img_ref_samples))

        # plot some reference samples for inspection
        if save_examples:
            plots_dir_ = f"{plots_dir}/{object_name}/"
            plot_ref_images(images_ref, masks_ref, vis_background, grid_size1, plots_dir_, title = "Reference Images", img_names = img_ref_samples)   
        
        inference_times = {}
        anomaly_scores = {}

        idx = 0
        # Evaluate anomalies for each anomaly type (and "good")
        query_groups = (['calibration'] if calibration_filenames else []) + type_anomalies
        # The official PCA mask uses NumPy's randomized SVD. Calibration must
        # not advance the random stream used for the unchanged test pipeline.
        test_rng_state = np.random.get_state() if calibration_filenames else None
        test_started = False
        for type_anomaly in tqdm(query_groups, desc = f"processing samples ({object_name})"):
            is_calibration = bool(calibration_filenames) and type_anomaly == 'calibration'
            data_dir = img_ref_folder if is_calibration else f"{data_root}/{object_name}/test/{type_anomaly}"

            if not is_calibration and not test_started:
                if test_rng_state is not None:
                    np.random.set_state(test_rng_state)
                if warmup_iters:
                    warmup_tensor, _ = model.prepare_image(f"{img_ref_folder}{img_ref_samples[0]}")
                    for _ in range(warmup_iters):
                        model.extract_features(warmup_tensor)
                    del warmup_tensor
                if full_pipeline_timing:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                test_started = True
            
            if save_patch_dists or save_tiffs:
                os.makedirs(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}", exist_ok=True)
            
            test_images = calibration_filenames if is_calibration else list_images(data_dir)
            for idx, img_test_nr in tqdm(enumerate(test_images), desc=f"Evaluating {object_name} ({type_anomaly})", leave=False, total=len(test_images)):
                # start measuring time (inference)
                if full_pipeline_timing:
                    torch.cuda.synchronize()
                start_time = time.perf_counter()
                image_test_path = f"{data_dir}/{img_test_nr}"

                # Extract test features
                image_test = cv2.cvtColor(cv2.imread(image_test_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                image_tensor2, grid_size2 = model.prepare_image(image_test)
                features2 = model.extract_features(image_tensor2)

                # Compute background mask
                if masking:
                    mask2 = model.compute_background_mask(features2, grid_size2, threshold=10, masking_type=masking)
                else:
                    mask2 = np.ones(features2.shape[0], dtype=bool)
                if save_examples and idx < 3:
                    vis_image_test_background = model.get_embedding_visualization(features2, grid_size2, mask2)

                # Discard irrelevant features
                features2 = features2[mask2]

                # Compute distances to nearest neighbors in M
                if knn_metric == "L2":
                    distances, match2to1 = knn_index.search(features2, k = knn_neighbors)
                    if knn_neighbors > 1:
                        distances = distances.mean(axis=1)
                    distances = np.sqrt(distances)

                elif knn_metric == "L2_normalized":
                    faiss.normalize_L2(features2) 
                    distances, match2to1 = knn_index.search(features2, k = knn_neighbors)
                    if knn_neighbors > 1:
                        distances = distances.mean(axis=1)
                    distances = distances / 2   # equivalent to cosine distance (1 - cosine similarity)

                output_distances = np.zeros_like(mask2, dtype=float)
                output_distances[mask2] = distances.squeeze()
                d_masked = output_distances.reshape(grid_size2)
                
                anomaly_map = None
                if full_pipeline_timing:
                    anomaly_score = mean_top1p(output_distances.flatten())
                    anomaly_map = dists2map(d_masked, image_test.shape)

                # save inference time
                torch.cuda.synchronize() # Synchronize CUDA kernels before measuring time
                inf_time = time.perf_counter() - start_time
                inference_times[f"{type_anomaly}/{img_test_nr}"] = inf_time
                if not full_pipeline_timing:
                    anomaly_score = mean_top1p(output_distances.flatten())
                anomaly_scores[f"{type_anomaly}/{img_test_nr}"] = anomaly_score

                if save_tiffs or prediction_callback is not None:
                    if anomaly_map is None:
                        anomaly_map = dists2map(d_masked, image_test.shape)
                if prediction_callback is not None:
                    prediction_callback(sample=f"{type_anomaly}/{img_test_nr}", image_path=image_test_path,
                                        patch_distances=d_masked, anomaly_map=anomaly_map,
                                        score=float(anomaly_score), seconds=inf_time,
                                        grid_size=grid_size2, image_shape=image_test.shape,
                                        foreground_patches=int(mask2.sum()), total_patches=int(mask2.size))

                # Save the anomaly maps (raw as .npy or full resolution .tiff files)
                img_test_nr = os.path.splitext(img_test_nr)[0]
                if save_tiffs:
                    tiff.imwrite(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_nr}.tiff", anomaly_map)
                if save_patch_dists:
                    np.save(f"{plots_dir}/anomaly_maps/seed={seed}/{object_name}/test/{type_anomaly}/{img_test_nr}.npy", d_masked)

                # Save some example plots (3 per anomaly type)
                if save_examples and idx < 3:

                    fig, (ax1, ax2, ax3, ax4,) = plt.subplots(1, 4, figsize=(16, 4))

                    # plot test image, PCA + mask
                    ax1.imshow(image_test)
                    ax2.imshow(vis_image_test_background)  

                    # plot patch distances 
                    d_masked[~mask2.reshape(grid_size2)] = 0.0
                    plt.colorbar(ax3.imshow(d_masked), ax=ax3, fraction=0.12, pad=0.05, orientation="horizontal")
                    
                    # image level anomaly score (mean(top 1%) of patches = empirical tail value at risk for quantile 0.99)
                    ax4.axvline(anomaly_score, color='r', linestyle='dashed', linewidth=1, label=f"Anomaly Score: {anomaly_score:.3f}")
                    ax4.legend()
                    ax4.hist(distances.flatten())

                    ax1.axis('off')
                    ax2.axis('off')
                    ax3.axis('off')

                    ax1.title.set_text("Test Image")
                    ax2.title.set_text("Test Image (PCA + Mask)")
                    ax3.title.set_text("Patch Distances (1NN)")
                    ax4.title.set_text("Histogram of Distances")

                    plt.suptitle(f"Object: {object_name}, Type: {type_anomaly}, img_path = ...{image_test_path[-40:]}, filtered patches (by masking)/all patches = {mask2.sum()}/{mask2.size}")

                    plt.tight_layout()
                    plt.savefig(f"{plots_dir}/{object_name}/examples/example_{type_anomaly}_{idx}.png")
                    plt.close()

        if run_stats is not None and full_pipeline_timing:
            run_stats.update(peak_gpu_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
                             peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2)

    return anomaly_scores, time_memorybank, inference_times
