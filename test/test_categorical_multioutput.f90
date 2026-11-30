program test_categorical_multioutput
 use sklearn_common,only:dp,require
 use sklearn_multioutput,only:multi_output_classifier,classifier_chain,label_set,multioutput_probability
 use sklearn_naive_bayes,only:categorical_nb
 implicit none
 type(categorical_nb)::base,manual,first,second
 type(multi_output_classifier)::model
 type(classifier_chain)::chain
 type(label_set)::classes(2)
 type(multioutput_probability),allocatable::prob(:)
 real(dp)::x(18,2),query(4,2),weights(18),augmented(18,3),qaug(4,3)
 real(dp),allocatable::want(:,:),actual(:,:)
 integer::y(18,2),i
 integer,allocatable::predicted(:,:),pfirst(:),psecond(:)
 do i=1,18
  x(i,:)=[real(mod(i,3),dp)+.2_dp,real(mod(i,2),dp)+.7_dp]
  y(i,:)=[mod(i,2),2+3*mod(i/2,2)];weights(i)=real(i,dp)/10
 end do
 query=x(:4,:);base%alpha=.4_dp;base%min_categories=6
 base%force_alpha=.false.;base%fit_prior=.false.
 call base%fit(x,y(:,1));classes(1)%values=[0,1];classes(2)%values=[2,5]
 call model%partial_fit(x(:6,:),y(:6,:),base,classes,weights(:6))
 call require(.not.allocated(model%classes_),'partial_fit must retain sklearn top-level class metadata availability')
 do i=1,2
  select type(child=>model%estimators_(i)%estimator_)
  type is(categorical_nb)
   call require(abs(sum(child%class_count_)-sum(weights(:6)))<1.e-14_dp,'first chunk must exclude fitted prototype counts')
   call require(child%alpha==.4_dp.and.child%min_categories==6,'clone lost categorical constructor controls')
   call require(.not.child%force_alpha.and..not.child%fit_prior,'clone lost categorical boolean controls')
  end select
 end do
 call model%partial_fit(x(7:,:),y(7:,:),sample_weight=weights(7:))
 prob=model%predict_proba(query)
 do i=1,2
  manual=base;call manual%fit(x,y(:,i),weights);want=manual%predict_proba(query)
  call require(all(prob(i)%classes==classes(i)%values),'per-output probability classes')
  call require(maxval(abs(prob(i)%values-want))<1.e-14_dp,'streamed categorical probabilities differ from batch fitting')
 end do
 call require(sum(base%class_count_)==18,'multioutput partial_fit mutated fitted prototype')
 chain%order=[2,1];call chain%fit(x,y,base,weights)
 first=base;second=base;call first%fit(x,y(:,2),weights)
 augmented(:,:2)=x;augmented(:,3)=real(y(:,2),dp);call second%fit(augmented,y(:,1),weights)
 pfirst=first%predict(query);qaug(:,:2)=query;qaug(:,3)=real(pfirst,dp);psecond=second%predict(qaug)
 predicted=chain%predict(query)
 call require(all(predicted(:,1)==psecond).and.all(predicted(:,2)==pfirst),'categorical chain output order and augmentation')
 actual=chain%predict_proba(query);want=first%predict_proba(query)
 call require(maxval(abs(actual(:,2)-want(:,2)))<1.e-14_dp,'first link probabilities')
 want=second%predict_proba(qaug)
 call require(maxval(abs(actual(:,1)-want(:,2)))<1.e-14_dp,'dependent link probabilities')
 call require(sum(base%class_count_)==18,'categorical chain mutated fitted prototype')
 chain=classifier_chain();chain%cv=3;chain%chain_method='predict_proba'
 call chain%fit(x,y,base,weights);actual=chain%predict_proba(query)
 call require(all(actual>=0).and.all(actual<=1),'categorical probability chain with cross-validation')
 call model%fit(x,y,base,weights)
 call require(allocated(model%classes_).and.size(model%classes_)==2,'batch fit top-level classes')
 x=-.3_dp;query=-.8_dp;y=1;y(:2,1)=0;y(3:4,2)=0
 chain=classifier_chain();chain%cv=3;chain%chain_method='predict_log_proba'
 call chain%fit(x,y,base,weights);predicted=chain%predict(query);actual=chain%predict_proba(query)
 call require(all(predicted==1).and.all(actual>.5_dp),'valid fractional log-probability chain links')
 print *,'categorical independent-output and classifier-chain tests passed'
end program
