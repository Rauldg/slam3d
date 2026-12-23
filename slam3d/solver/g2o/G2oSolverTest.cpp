#define BOOST_TEST_MODULE "G2oSolverTest"

#include "G2oSolver.hpp"

#include <slam3d/core/FileLogger.hpp>
#include <slam3d/core/test_templates/SolverTest.hpp>

using namespace slam3d;

static VertexObject make_vertex(IdType id, bool fixed)
{
	VertexObject v;
	v.index = id;
	v.correctedPose = Transform::Identity();
	v.fixed = fixed;
	return v;
}

// Three consistent measurements x=1 between two vertices and one outlier x=11,
// all created by "DummySensor". The kernel is only used for the sensors in robust_sensors.
static double estimate_with_outlier(double kernel_width, const std::set<std::string>& robust_sensors)
{
	Clock clock;
	FileLogger logger(clock, "g2o_robust.log");
	G2oSolver solver(&logger);
	solver.setRobustKernel(kernel_width, robust_sensors);

	solver.addVertex(make_vertex(1, true));
	solver.addVertex(make_vertex(2, false));
	for(double x : {1.0, 1.0, 1.0, 11.0})
	{
		Transform tf(Eigen::Translation<double, 3>(x, 0, 0));
		solver.addEdge(1, 2, SE3Constraint::Ptr(new SE3Constraint("DummySensor", tf, Covariance<6>::Identity())));
	}
	solver.compute(100);

	for(const IdPose& p : solver.getCorrections())
	{
		if(p.first == 2)
			return p.second.translation().x();
	}
	return NAN;
}

BOOST_AUTO_TEST_CASE(g2o_robust_kernel)
{
	// Without kernel the outlier pulls the least-squares mean to (3+11)/4 = 3.5
	BOOST_CHECK_CLOSE(estimate_with_outlier(0, {"DummySensor"}), 3.5, 1);
	// With Huber (width 0.5) the outlier's pull is bounded: x = 1 + 0.5/3
	BOOST_CHECK_CLOSE(estimate_with_outlier(0.5, {"DummySensor"}), 1.0 + 0.5 / 3.0, 5);
	// Edges of a sensor that is not in the list are not robustified
	BOOST_CHECK_CLOSE(estimate_with_outlier(0.5, {"OtherSensor"}), 3.5, 1);
}

// Two gravity measurements that contradict each other: level (covariance 1) and 0.2 rad of roll.
static double roll_between_gravity_priors(double covariance_of_tilted)
{
	Clock clock;
	FileLogger logger(clock, "g2o_gravity.log");
	G2oSolver solver(&logger);
	solver.addVertex(make_vertex(1, true));
	solver.addVertex(make_vertex(2, false));
	solver.addEdge(1, 2, SE3Constraint::Ptr(new SE3Constraint("DummySensor", Transform::Identity(), Covariance<6>::Identity() * 1e-6)));
	const Direction up = Direction::UnitZ();
	const Direction tilted = Eigen::AngleAxisd(-0.2, Direction::UnitX()) * up;
	solver.addEdge(2, 0, GravityConstraint::Ptr(new GravityConstraint("Level", up, up, Covariance<2>::Identity())));
	solver.addEdge(2, 0, GravityConstraint::Ptr(new GravityConstraint("Tilted", tilted, up, Covariance<2>::Identity() * covariance_of_tilted)));
	solver.compute(100);
	for(const IdPose& p : solver.getCorrections())
	{
		if(p.first == 2)
			return Eigen::AngleAxisd(p.second.linear()).angle();
	}
	return NAN;
}

BOOST_AUTO_TEST_CASE(g2o_gravity_covariance)
{
	// A larger covariance makes the prior weaker: the share of the tilted one is (1/c) / (1 + 1/c)
	BOOST_CHECK_CLOSE(roll_between_gravity_priors(1.0), 0.2 / 2, 3);
	BOOST_CHECK_CLOSE(roll_between_gravity_priors(4.0), 0.2 / 5, 3);
}

BOOST_AUTO_TEST_CASE(g2o_optimization)
{
	Clock clock;
	FileLogger logger(clock, "boost_graph.log");
	logger.setLogLevel(DEBUG);
	Solver* solver = new G2oSolver(&logger);
	test_optimization(solver);
	delete solver;
}
