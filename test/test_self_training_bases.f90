program test_self_training_bases
 use sklearn_common,only:dp,require
 use sklearn_self_training,only:self_training_classifier
 use sklearn_neural_network,only:mlp_classifier
 use sklearn_naive_bayes,only:gaussian_nb,multinomial_nb
 use sklearn_linear_model,only:perceptron
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan,ieee_value,ieee_quiet_nan
 implicit none
 type(self_training_classifier)::model
 type(mlp_classifier)::mlp
 type(gaussian_nb)::gaussian
 type(multinomial_nb)::discrete
 type(perceptron)::perc
 real(dp)::x(12,1),positive(12,1),zero(4,1),ignored(4,1)
 real(dp),allocatable::prob(:,:)
 integer::y(12),full(12),small(4),i
 do i=1,12
  x(i,1)=real(i,dp)-6.5_dp;positive(i,1)=real(i,dp)
 end do
 full=[2,2,2,2,2,2,5,5,5,5,5,5];y=full;y(4:9)=-1
 mlp%hidden_layer_sizes=[3];mlp%solver='sgd';mlp%max_iter=3;mlp%batch_size=7
 mlp%random_state=42;mlp%shuffle=.false.;mlp%warm_start=.true.;mlp%n_iter_no_change=100
 call mlp%fit(x,full)
 call require(mlp%t_==36,'MLP prototype counter')
 model%threshold=0;call model%fit(x,y,mlp)
 call require(model%n_iter_==1.and.model%termination_condition_=='all_labeled','one-step warm self-training')
 select type(base=>model%estimator_)
 type is(mlp_classifier)
  call require(base%t_==54,'MLP clone must start fresh then retain warm state across the final refit')
  call require(size(base%loss_curve_)==6,'MLP warm loss history must span both internal fits')
 end select
 call require(mlp%t_==36.and.size(mlp%loss_curve_)==3,'self-training modified the fitted prototype')
 call model%fit(x,y,mlp)
 select type(base=>model%estimator_)
 type is(mlp_classifier)
  call require(base%t_==54,'a second wrapper fit must make a fresh clone')
 end select
 model%max_iter=0;perc%max_iter=3;perc%tol=-1;perc%shuffle=.false.
 call model%fit(x,y,perc)
 call require(model%n_iter_==0.and.size(model%classes_)==2,'a no-probability base may use supervised-only fitting')
 prob=model%decision_function(x)
 call require(all(shape(prob)==[12,1]),'Perceptron decisions must be delegated')
 call require(.not.allocated(perc%classes_),'unfitted Perceptron prototype was mutated')
 discrete%alpha=.4_dp;call discrete%fit(positive,full)
 model%max_iter=3;call model%fit(positive,y,discrete)
 select type(base=>model%estimator_)
 class is(multinomial_nb)
  call require(sum(base%class_count_)==12,'mandatory final NB fit must replace learned counts')
 end select
 call require(sum(discrete%class_count_)==12,'discrete NB prototype counts changed')
 zero=0;small=[0,1,-1,-1];model%threshold=.8_dp
 call model%fit(zero,small,gaussian)
 call require(model%n_iter_==1.and.model%termination_condition_=='no_change','NaN confidence cannot pass a finite threshold')
 call require(all(model%transduction_==small),'undefined Gaussian probabilities must leave unlabeled rows unchanged')
 prob=model%predict_proba(zero)
 call require(all(ieee_is_nan(prob)),'undefined base probabilities must retain source quiet NaNs')
 prob=model%predict_log_proba(zero)
 call require(all(ieee_is_nan(prob)),'undefined delegated log probabilities must remain quiet NaNs')
 ignored(:,1)=[0._dp,1._dp,ieee_value(0._dp,ieee_quiet_nan),ieee_value(0._dp,ieee_quiet_nan)]
 model%max_iter=0;call model%fit(ignored,small,gaussian)
 call require(model%n_iter_==0,'unvisited NaN rows must be delegated only when used by a base')
 print *,'self-training base dispatch tests passed'
end program
