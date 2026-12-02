#include "cuda/cuda_sorter.h"
#include "run.h"

int main(int argc, char *argv[])
{
	return run(argc, argv, make_cuda_sorter);
}
