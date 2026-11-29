program scorers_example
 use sklearn,only:dp,ridge,named_scorer,get_scorer
 implicit none
 type(ridge)::model
 type(named_scorer)::scorer
 real(dp)::x(6,1),y(6)
 x(:,1)=[1._dp,2._dp,3._dp,4._dp,5._dp,6._dp]
 y=1+2*x(:,1)
 call model%fit(x,y)
 scorer=get_scorer('neg_median_absolute_error')
 print *,scorer%name(),scorer%score(model,x,y)
end program
