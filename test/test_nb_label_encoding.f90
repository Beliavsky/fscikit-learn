program test_nb_label_encoding
 use sklearn_common,only:dp,require
 use sklearn_naive_bayes,only:multinomial_nb,bernoulli_nb,complement_nb
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::ieee_arithmetic,only:ieee_is_nan
 implicit none
 real(dp)::x(6,3)
 integer::i,k,kind,scenario
 integer,allocatable::y(:),classes(:)
 class(multinomial_nb),allocatable::dense,sparse
 type(csr_matrix)::a
 x=reshape([1._dp,0._dp,2._dp,1._dp,0._dp,3._dp, &
  0._dp,3._dp,1._dp,2._dp,1._dp,0._dp,2._dp,1._dp,0._dp,3._dp,2._dp,1._dp],[6,3])
 a=csr_from_dense(x)
 do kind=0,2
  do scenario=1,4
   select case(kind)
   case(0);allocate(multinomial_nb::dense,sparse)
   case(1);allocate(bernoulli_nb::dense,sparse)
   case(2);allocate(complement_nb::dense,sparse)
   end select
   select case(scenario)
   case(1);classes=[10,20];y=[1,2,1,2,1,2]
   case(2);classes=[10,20,30];y=[1,2,1,2,1,2]
   case(3);classes=[10];y=[1,2,3,1,2,3]
   case(4);classes=[10,20];y=[10,20,99,10,20,99]
   end select
   call dense%partial_fit(x,y,classes);call sparse%partial_fit(a,y,classes)
   call require(all(dense%class_count_==sparse%class_count_),'dense/CSR label encoding class counts agree')
   call require(all(dense%feature_count_==sparse%feature_count_),'dense/CSR label encoding feature counts agree')
   select case(scenario)
   case(1)
    call require(all(dense%class_count_==[6._dp,0._dp]),'unknown binary labels are negative-class indicators')
   case(2)
    call require(all(dense%class_count_==0).and.all(dense%feature_count_==0), &
     'unknown multiclass labels contribute no indicators')
    call require(all(ieee_is_nan(dense%class_log_prior_)),'zero-mass learned class priors retain IEEE NaNs')
   case(3)
    call require(dense%class_count_(1)==6,'a single declared class receives every training row')
   case(4)
    call require(all(dense%class_count_==[2._dp,2._dp]),'multiclass targets preserve zero indicators for unknown rows')
   end select
   deallocate(dense,sparse)
  end do
 end do
 print *,'discrete NB label-binarization tests passed'
end program
