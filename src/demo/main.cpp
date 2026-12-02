// A live demo: every frame of the camera is sorted for a fixed time budget, and shown next to the original.
// The faster the sorter is, the more sorted the image gets within the budget, which is why --fps is the knob.

#include "cpu/cpu_sorter.h"
#include "score.h"
#include "sorter.h"
#ifdef PIXEL_SORTER_HAS_CUDA
#include "cuda/cuda_sorter.h"
#endif

#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <thread>

using Clock = std::chrono::steady_clock;

// tools/rgb2lab.py stores CIELAB as unsigned integers: (value + 128) * 82, with an alpha of 255
static const float PRECISION_COMPENSATION = 82.0f;
static const float SIGNED_TO_UNSIGNED = 128.0f;

struct DemoOptions
{
	int fps = 30;
	int width = 320;
	int height = 180;
	int camera = 0;
	int kernel_radius = 15;
	int window_scale = 3;
	bool use_cpu = false;
	int frames = 0;
};

static void print_usage(const char *program_name)
{
	std::cerr << "Usage: " << program_name << " [--fps N] [--width W] [--height H] [--camera INDEX] [--kernel-radius R] [--scale S] [--cpu] [--frames N]\n\n"
			  << "  --fps N              Frames per second to show, which gives every frame 1000 / N milliseconds of sorting (default: 30)\n"
			  << "  --width W, --height H  The camera image is downscaled to this size before sorting (default: 320x180)\n"
			  << "  --camera INDEX       Which camera to use (default: 0)\n"
			  << "  --kernel-radius R    The sorter's kernel radius (default: 15)\n"
			  << "  --scale S            How many times bigger the window is than the image (default: 3)\n"
			  << "  --frames N           Quit after N frames and print the average FPS, steps per frame and score (default: 0, which runs until you quit)\n"
			  << "  --cpu                Sort on the CPU, even when this was built with CUDA\n\n"
			  << "Press q or escape to quit.\n";
}

static DemoOptions parse_options(int argc, char *argv[])
{
	DemoOptions options;

	for (int i = 1; i < argc; i++)
	{
		const std::string arg = argv[i];
		const bool has_value = i + 1 < argc;

		if (arg == "--fps" && has_value)
		{
			options.fps = std::stoi(argv[++i]);
		}
		else if (arg == "--width" && has_value)
		{
			options.width = std::stoi(argv[++i]);
		}
		else if (arg == "--height" && has_value)
		{
			options.height = std::stoi(argv[++i]);
		}
		else if (arg == "--camera" && has_value)
		{
			options.camera = std::stoi(argv[++i]);
		}
		else if (arg == "--kernel-radius" && has_value)
		{
			options.kernel_radius = std::stoi(argv[++i]);
		}
		else if (arg == "--scale" && has_value)
		{
			options.window_scale = std::stoi(argv[++i]);
		}
		else if (arg == "--frames" && has_value)
		{
			options.frames = std::stoi(argv[++i]);
		}
		else if (arg == "--cpu")
		{
			options.use_cpu = true;
		}
		else
		{
			print_usage(argv[0]);
			exit(EXIT_FAILURE);
		}
	}

	if (options.fps <= 0 || options.width <= 0 || options.height <= 0 || options.window_scale <= 0)
	{
		print_usage(argv[0]);
		exit(EXIT_FAILURE);
	}

	return options;
}

// Encodes a BGR image the way tools/rgb2lab.py does
static std::vector<uint16_t> encode_lab(const cv::Mat &bgr)
{
	cv::Mat float_bgr;
	bgr.convertTo(float_bgr, CV_32FC3, 1.0 / 255.0);

	cv::Mat lab;
	cv::cvtColor(float_bgr, lab, cv::COLOR_BGR2Lab);

	std::vector<uint16_t> pixels(static_cast<size_t>(bgr.rows) * bgr.cols * 4);
	for (int y = 0; y < bgr.rows; y++)
	{
		const cv::Vec3f *row = lab.ptr<cv::Vec3f>(y);
		for (int x = 0; x < bgr.cols; x++)
		{
			uint16_t *pixel = &pixels[(static_cast<size_t>(y) * bgr.cols + x) * 4];
			for (int channel = 0; channel < 3; channel++)
			{
				pixel[channel] = static_cast<uint16_t>(std::lround((row[x][channel] + SIGNED_TO_UNSIGNED) * PRECISION_COMPENSATION));
			}
			pixel[3] = 255;
		}
	}

	return pixels;
}

// The inverse of encode_lab()
static cv::Mat decode_lab(const std::vector<uint16_t> &pixels, int width, int height)
{
	cv::Mat lab(height, width, CV_32FC3);
	for (int y = 0; y < height; y++)
	{
		cv::Vec3f *row = lab.ptr<cv::Vec3f>(y);
		for (int x = 0; x < width; x++)
		{
			const uint16_t *pixel = &pixels[(static_cast<size_t>(y) * width + x) * 4];
			for (int channel = 0; channel < 3; channel++)
			{
				row[x][channel] = pixel[channel] / PRECISION_COMPENSATION - SIGNED_TO_UNSIGNED;
			}
		}
	}

	cv::Mat float_bgr;
	cv::cvtColor(lab, float_bgr, cv::COLOR_Lab2BGR);

	cv::Mat bgr;
	float_bgr.convertTo(bgr, CV_8UC3, 255.0);
	return bgr;
}

static void draw_text(cv::Mat &image, const std::string &text, int line)
{
	const cv::Point origin(10, 28 + line * 28);
	cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
	cv::putText(image, text, origin, cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

// Keeps reading the camera on its own thread, since a read blocks until the camera has its next frame, which
// would otherwise eat into the time budget of the frame being sorted
class CameraGrabber
{
public:
	explicit CameraGrabber(cv::VideoCapture &camera)
		: camera(camera), thread([this]
								  {
			cv::Mat frame;
			while (!stop)
			{
				if (!this->camera.read(frame) || frame.empty())
				{
					failed = true;
					return;
				}
				std::lock_guard<std::mutex> lock(mutex);
				frame.copyTo(latest);
			} })
	{
	}

	~CameraGrabber()
	{
		stop = true;
		thread.join();
	}

	// Returns false if the camera failed. This waits for the very first frame.
	bool get_latest(cv::Mat &out)
	{
		while (!failed)
		{
			{
				std::lock_guard<std::mutex> lock(mutex);
				if (!latest.empty())
				{
					latest.copyTo(out);
					return true;
				}
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
		}
		return false;
	}

private:
	cv::VideoCapture &camera;
	std::mutex mutex;
	cv::Mat latest;
	std::atomic<bool> stop{false};
	std::atomic<bool> failed{false};
	std::thread thread;
};

int main(int argc, char *argv[])
{
	const DemoOptions options = parse_options(argc, argv);

	cv::VideoCapture camera(options.camera);
	if (!camera.isOpened())
	{
		std::cerr << "Couldn't open camera " << options.camera << std::endl;
		return EXIT_FAILURE;
	}

	SorterFactory make_sorter = make_cpu_sorter;
	const char *backend_name = "CPU";
#ifdef PIXEL_SORTER_HAS_CUDA
	if (!options.use_cpu)
	{
		make_sorter = make_cuda_sorter;
		backend_name = "CUDA";
	}
#endif

	CameraGrabber grabber(camera);

	// The sorters read their settings from the command line arguments, which this fakes
	const std::string radius = std::to_string(options.kernel_radius);
	std::vector<char *> fake_argv = {const_cast<char *>("demo"), const_cast<char *>("--kernel-radius"), const_cast<char *>(radius.c_str()), const_cast<char *>("input"), const_cast<char *>("output")};
	const Args args(static_cast<int>(fake_argv.size()), fake_argv.data());

	std::random_device random_device;
	const auto frame_duration = std::chrono::duration<double>(1.0 / options.fps);

	// How long the previous frame took after sorting, which the next frame subtracts from its budget
	double after_sort_seconds = 0;
	double shown_fps = 0;
	auto previous_frame_start = Clock::now();
	// Starts after the first frame, so the warming up of the camera and the GPU doesn't count
	auto demo_start = Clock::now();
	int frames_shown = 0;
	uint64_t total_steps = 0;
	double total_score = 0;

	while (true)
	{
		const auto frame_start = Clock::now();

		cv::Mat camera_frame;
		if (!grabber.get_latest(camera_frame))
		{
			std::cerr << "Couldn't read a frame from the camera" << std::endl;
			return EXIT_FAILURE;
		}

		cv::Mat small;
		cv::resize(camera_frame, small, cv::Size(options.width, options.height), 0, 0, cv::INTER_AREA);

		// The sorters swap pairs of pixels, so there has to be an even number of them
		if (small.cols * small.rows % 2 != 0)
		{
			small = small.colRange(0, small.cols - 1).clone();
		}
		const int width = small.cols;
		const int height = small.rows;

		std::vector<uint16_t> pixels = encode_lab(small);
		const int pixel_count = width * height;
		const int kernel_radius = std::min(options.kernel_radius, std::max(width, height) - 1);
		SortProblem problem{args, std::move(pixels), width, height, kernel_radius, pixel_count, pixel_count / 2, false};

		// The sorters print what they are doing, which would be every frame
		std::streambuf *cout_buffer = std::cout.rdbuf(nullptr);
		std::unique_ptr<Sorter> sorter = make_sorter(problem, random_device());
		std::cout.rdbuf(cout_buffer);

		const auto deadline = frame_start + std::chrono::duration_cast<Clock::duration>(frame_duration - std::chrono::duration<double>(after_sort_seconds));
		uint64_t steps = 0;
		do
		{
			sorter->step();
			steps++;
		} while (Clock::now() < deadline);

		const std::vector<uint16_t> &sorted_pixels = sorter->get_pixels();
		const auto after_sort_start = Clock::now();

		const double score = get_score(sorted_pixels, width, height, kernel_radius);
		cv::Mat sorted = decode_lab(sorted_pixels, width, height);

		// The original on the left, and the sorted image on the right
		cv::Mat combined;
		cv::hconcat(small, sorted, combined);
		cv::resize(combined, combined, cv::Size(), options.window_scale, options.window_scale, cv::INTER_NEAREST);

		draw_text(combined, std::string(backend_name) + ", " + std::to_string(sorter->attempted_swaps / 1000000) + "M attempted swaps (" + std::to_string(steps) + " steps)", 0);
		char buffer[64];
		std::snprintf(buffer, sizeof(buffer), "score %.1f (lower is better), %.1f / %d FPS", score, shown_fps, options.fps);
		draw_text(combined, buffer, 1);

		cv::imshow("pixel-sorter", combined);
		const int key = cv::waitKey(1);
		if (key == 'q' || key == 27)
		{
			break;
		}

		after_sort_seconds = std::chrono::duration<double>(Clock::now() - after_sort_start).count();

		// Sleeping out the rest of the frame keeps the FPS consistent when the camera is faster than the budget
		std::this_thread::sleep_until(frame_start + std::chrono::duration_cast<Clock::duration>(frame_duration));

		const auto now = Clock::now();
		const double seconds = std::chrono::duration<double>(now - previous_frame_start).count();
		shown_fps = shown_fps == 0 ? 1 / seconds : 0.9 * shown_fps + 0.1 / seconds;
		previous_frame_start = now;

		frames_shown++;
		if (frames_shown == 1)
		{
			demo_start = now;
		}
		total_steps += steps;
		total_score += score;
		if (options.frames > 0 && frames_shown >= options.frames)
		{
			const double total_seconds = std::chrono::duration<double>(now - demo_start).count();
			std::printf("%s: %d frames, %.1f FPS, %.1f steps per frame, average score %.1f\n", backend_name, frames_shown, (frames_shown - 1) / total_seconds, static_cast<double>(total_steps) / frames_shown, total_score / frames_shown);
			break;
		}
	}

	return EXIT_SUCCESS;
}
