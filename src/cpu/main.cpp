#include "cpu/cpu_sorter.h"
#include "run.h"

int main(int argc, char *argv[])
{
	return run(argc, argv, make_cpu_sorter);
}
